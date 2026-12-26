"""Exercise the released Music3 validators before allocating a native training model."""
import argparse
import json
from pathlib import Path

from music3 import lifecycle
from music3.native_assets import PROFILE
from music3.sample import check
from music3_scoped.ownership import guard

def configure():
    import torch
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--concept", choices=["piano", "brightness"], default="piano")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    configure()
    root = args.model_dir.resolve(strict=True)
    rows = json.loads(Path(__file__).with_name("panels").joinpath("teachers.json").read_text())[args.concept]
    options = dict(rows=rows, width=4096, device="cuda:0", base_precision="bfloat16",
                   pg_source_profile="release-0.11.1", penalty_input_domain="continuous",
                   native_numerical_profile=PROFILE, model_dir=str(root),
                   manifest=str(root/"qualification-manifest.json"), manifest_sha256=args.manifest_sha256,
                   steps=128, batch=2, seed=args.seed, lr=1e-6, d_lr_mult=18000.000000000004,
                   prior_lr_mult=29999.999999999996, ema_decay=None, checkpointing=True)
    print(json.dumps(guard(), sort_keys=True), flush=True)
    lifecycle.validate(options)
    print("native response metadata accepted", flush=True)
    from music3.merge import MODEL
    print(json.dumps(check(dict(model=MODEL, options={"model_dir": str(root), "device":"cuda:0"}))), flush=True)

if __name__ == "__main__":
    main()
