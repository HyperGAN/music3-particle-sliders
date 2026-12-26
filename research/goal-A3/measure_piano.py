"""Run the archival HTDemucs6S piano instrument on one complete rendered stereo WAV.

Use the original frozen interpreter, local separator source packet and model authority.
Each invocation is a new process so that the separator's initial RNG state is reproducible.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import random
import sys

SOURCE_MAP = "e95468dbbc8c7fc41fa3c8186781578b7f582b1fac006ad31e9776347a038d38"
AUTHORITY = "90218869d0549a4ae787093b32c1e68666721646a8dcae3d71ad8bcd0d5a9648"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "authority", "wav", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    root = args.source.resolve(strict=True)
    record = (root / "required-source-map-v1.json").read_bytes()
    if digest(record) != SOURCE_MAP:
        raise ValueError("Frozen source manifest differs")
    for item in json.loads(record)["records"]:
        original = Path(item["path"]).resolve(strict=True)
        if digest(original.read_bytes()) != item["sha256"]:
            raise ValueError("Original instrument files differ")
    if not any(Path(r["path"]) == root / "measure.py" for r in json.loads(record)["records"]):
        raise ValueError("Original instrument root differs")
    sys.path.insert(0, str(root))
    from measure import checked_json, instrument, verify_model_authority
    authority = checked_json(args.authority, AUTHORITY)
    weight, versions = verify_model_authority(authority)
    import demucs
    from demucs.api import Separator
    import numpy as np
    import soundfile as sf
    import torch
    from descriptor import mixture_attack_sharpness

    installed = Path(demucs.__file__).resolve().parent.parent
    for item in json.loads((root / "official-source-records-v1.json").read_bytes())["records"]:
        rel = item["repository_path"]
        if rel.startswith("demucs/") and (installed / rel).read_bytes() != Path(item["path"]).read_bytes():
            raise ValueError(f"Installed Demucs source differs at {rel}")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.manual_seed(0)
    separator = Separator(model="htdemucs_6s", repo=Path(authority["model_repo"]), device="cpu",
                          shifts=0, split=True, overlap=0.25, progress=False, jobs=0)
    separator.model.eval().requires_grad_(False)
    if separator.samplerate != 44100 or separator.audio_channels != 2:
        raise ValueError("Original separator output shape required")
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in separator.model.parameters()):
        raise ValueError("Original CPU float32 separator required")
    data = args.wav.read_bytes()
    x, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    if rate != 44100 or x.shape[1] != 2 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected a complete finite Music3 stereo WAV")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    with torch.no_grad():
        _, stems = separator.separate_tensor(torch.from_numpy(np.ascontiguousarray(x.T)).clone(), sr=rate)
    piano = stems["piano"]
    if tuple(piano.shape) != (2, len(x)) or not torch.isfinite(piano).all().item():
        raise ValueError("Invalid full-length piano estimate")
    value, audit = mixture_attack_sharpness(piano.numpy().T, rate)
    if not 0 <= value <= 1:
        raise ValueError("Invalid piano intensity")
    audit.update(piano_source_identified="learned_piano_estimate_not_ground_truth", descriptor_only=False)
    result = dict(file=dict(bytes=len(data), sha256=digest(data)), intensity=value, stem="piano", audit=audit,
                  full_input_frames=len(x), measured_stem_frames=int(piano.shape[-1]), source_map_sha256=SOURCE_MAP,
                  model_authority_sha256=AUTHORITY, model_weight_sha256=weight["sha256"], versions=versions,
                  instrument=instrument()["instrument_id"])
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
