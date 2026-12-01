"""Authenticate the two saved teacher rows from the interrupted GPU0 collector."""

import hashlib
import json
from pathlib import Path

import torch
from music3 import lifecycle, native_binding
from music3_scoped import cache

ROW_HASHES = [
    "f4c63a7a02a1bee7f0cdf5424e01d979e5154ce5cabdcbba243afbe3f305520f",
    "1fdfbcf3a1eb885a3f30488c7081acab53e935040405e0903b96e381506676d3",
]
SOURCE_HASHES = {
    "collector.py": "95d9b5ef18aa6784b6606c3edd25fe0a9b25f55a62568913c300f95767ebb085",
    "teachers.json": "9299854d45d43f1659e51f10d74a6a5b08e793decf21611b2717fea7644e3aa7",
    "lifecycle.py": "1d5376b3da491e00e111b97dd466424ba5cc7d9403eb7f85735d0ce41dc0298e",
    "native_binding.py": "7de6829a29e9072dff873727843d2ba3f8cfc6120282ebce30ae431b13b633a8",
}
MODEL_MANIFEST = "6f08547501d9d38294c91131d22b162fc5d04c683dd258d3b408522558ced7f2"


def verify_saved_rows(args):
    if args.concept != "piano" or args.seed != 1 or args.partial is None or args.manifest_sha256 != MODEL_MANIFEST:
        raise ValueError("Recovery is bound to the original piano seed-1 teacher provenance")
    paths = [args.partial/f"teacher-{i}.pt" for i in range(2)]
    expected = dict(zip(paths, ROW_HASHES))
    for path in (args.partial/"collector.py", args.partial/"teachers.json", Path(lifecycle.__file__), Path(native_binding.__file__)):
        expected[path] = SOURCE_HASHES[path.name]
    expected[args.model_dir/"qualification-manifest.json"] = MODEL_MANIFEST
    for path, sha in expected.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(f"Saved teacher provenance differs at {path.name}")
    fields = [cache.restore(torch.load(path, map_location="cpu", weights_only=True), "cpu") for path in paths]
    cache.validate_prepared(fields, dict(lane="native4096", width=4096, max_sequence_length=256))
    return fields, paths


def verified_config(args):
    """Use the model identity already authenticated by the first recovery run."""
    if args.cache is None:
        raise ValueError("Expected the original recovery cache and JSON evidence")
    data = (args.cache/"completed.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != "5be13c62d5d2c7f5b9e1c6bee04545bf11c3eb063d1a23f185c1b2357e7b9038":
        raise ValueError("Prior verified model and teacher evidence changed")
    completed = json.loads(data)
    config = completed["config"]
    if config != json.loads((args.cache/"verified-config.json").read_bytes()):
        raise ValueError("Verified model configuration differs from the prior recovery")
    if hashlib.sha256((args.cache/"cache.pt").read_bytes()).hexdigest() != completed["cache"]["sha256"]:
        raise ValueError("Original refused cache differs")
    return config
