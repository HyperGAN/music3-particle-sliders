# Music3 native Torch 2.13 qualification profile

This Linux x86-64 / CPython 3.12 wheel installs the Music3 AR backend with the
official hash-pinned Torch 2.13.0+cu126 archive. It uses ParticleGAN 0.18.0,
core 0.18.0 (`9700a8ef`), the pinned caption packer, and the approved MiniMaxAI/MiniMax-Music3
revision. Fresh training defaults to Unified v20. Install the candidate
`0.3.1+torch213cu126` in a new environment to pick up the paired backends
and native provenance file. The optional `[vibe]` extra uses the same Vibe
source as the standard wheel.

Build and install from the checkout in a fresh environment.

```bash
python3.12 -m venv .venv-torch213
. .venv-torch213/bin/activate
python -m pip install ./native-torch213
python -m pip check
CUDA_VISIBLE_DEVICES='' CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_OFFLINE=1 \
  python -I native-torch213/verify.py /path/to/approved/staged-snapshot
```

The path must contain the release's `qualification-manifest.json`,
`language_model/` and `tokenizer/`. The CPU verification hashes the complete
approved files, checks the production Qwen3 architecture and BF16 shard
headers, loads the actual tokenizer and checks the artifact identities again.
It never downloads model weights. Build the previous ParticleGAN 0.11.1
cohort from its [original product revision](https://github.com/HyperGAN/music3-particle-sliders/tree/3605caf34ebed0d7ee67c52e10bde365fb3d05ab).

Adding `--cpu-response` runs all 36 pretrained decoder blocks one at a time on
one CPU thread. The previous cohort's comparison used
`--cpu-response --reference` in its original 0.3.0 environment. For
`piano<|audio_start|>` (token IDs 79, 13088, 151669), all 36 intermediate
BF16 byte hashes and the final [1,3,4096] normalized hidden response were
identical on both tested builds. The final SHA-256 was
`e12926de8668938e99edd4b69f3d1feed0aaf56ab66139071c40729e991f9a63`.

For a fresh native qualification use
`music3-bf16-eager-strict-engine-torch213-cu126-v1` with the documented
`release-0.18.0` / `continuous` pair. Use the original product revision and
profile to resume an original checkpoint. Before promoting this candidate for
pretrained work, the accelerator maintainer must schedule a free GPU, apply
a current resource guardian and the strict numerical policy, validate the full frozen checkpoint,
compare uninterrupted and resumed native updates, and measure peak memory.
Matched-seed audio comparisons and listening are separate from AR response
validation.
