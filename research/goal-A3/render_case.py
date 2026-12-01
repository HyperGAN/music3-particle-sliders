"""Render one registered A3 case with the released Music3 model, sampler and local encoder."""
import argparse
from contextlib import nullcontext
import json
import subprocess
from pathlib import Path

from music3 import sample
from music3_scoped import file_pin
from native_preflight import configure


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--case", required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--role", choices=["detached","reference","attached"], required=True)
    p.add_argument("--export", type=Path, help="Directory from the native export check")
    p.add_argument("--strength", type=float, required=True)
    p.add_argument("--allocator-gib", type=int, choices=(22,35), default=22,
                   help="Use 35 only under the Music3 finished-audio 36 GiB device/28 GiB RSS guard")
    p.add_argument("--schedule", choices=("constant","cached-constant","alternating"), default="constant")
    args = p.parse_args()
    if args.schedule != "constant" and args.role != "attached":
        p.error("Per-step semantic strengths require an attached native export")
    if not 0 <= args.strength <= 1 or (args.role != "attached" and args.strength != 0):
        p.error("Detached and reference renders require zero strength")
    if (args.role == "attached") != (args.export is not None):
        p.error("Only attached renders take a qualified native export")
    cases = json.loads((Path(__file__).with_name("panels")/"cases.json").read_text())
    case = next(c for c in cases if c["id"] == args.case)
    adapter = None
    raw_sha = None
    if args.export:
        adapter = args.export/"adapter.safetensors"
        record = json.loads((args.export/"export-check.json").read_text())
        if (record["lane"] != "native4096" or record["safetensors_sha256"] != file_pin(adapter).sha256
            or not record["complete_tensor_state_equal"] or not record["base_hidden_equals_zero"]):
            raise ValueError("Native adapter parity is unverified")
        raw_sha = record["scoped_raw_sha256"]
    args.out = args.out.absolute()
    args.out.mkdir(parents=True, exist_ok=False)
    root = args.model_dir.resolve(strict=True)
    scene = dict(prompt=case["reference_caption"] if args.role == "reference" else case["caption"],
                 lyrics=case["lyrics"], seed=case["render_seed"], duration_sec=case["seconds"])
    req = dict(model=sample.MODEL, scene=scene, options=dict(model_dir=str(root),device="cuda:0"),
               output=str(args.out/"clip.mp3"), adapter=str(adapter) if adapter else None, strength=args.strength)
    configure()
    import torch
    torch.cuda.set_per_process_memory_fraction((args.allocator_gib*2**30)/torch.cuda.get_device_properties(0).total_memory, 0)
    trace = {}
    from scheduled_render import bind
    with bind(args.schedule, trace) if args.schedule != "constant" else nullcontext():
        result = sample.render(req)
    wav = args.out/"clip.wav"
    subprocess.run([sample._encoder(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", result["output"],
                    "-c:a", "pcm_f32le", str(wav)], check=True)
    import soundfile as sf
    info = sf.info(wav)
    if info.channels != 2 or info.samplerate != 44100 or info.frames < 1:
        raise ValueError("Music3 did not return 44.1 kHz stereo audio")
    receipt = dict(case=case, role=args.role, strength=args.strength, schedule=args.schedule, step_trace=trace or None, raw_sha256=raw_sha,
                   source_model_manifest_sha256=file_pin(root/"qualification-manifest.json").sha256,
                   mp3_sha256=file_pin(result["output"]).sha256, decoded_wav_sha256=file_pin(wav).sha256,
                   decoder="released music3.sample.render; ffmpeg MP3 decode to float32 PCM",
                   frames=info.frames, rate=info.samplerate, channels=info.channels)
    (args.out/"clip.json").write_text(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
