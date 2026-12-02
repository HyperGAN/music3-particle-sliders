# Replaying the A3 music evidence

Use a checkout of Music3 main at `c6b57616186cc4f9d324f264cd6ac79e482d86d6` for the runtime and pins, and this research branch for the scripts. Product develop and main have different release histories. The research files deliberately live outside the shipped package. Install the exact Python 3.12 Music3 native environment documented in main's `NATIVE-CONTINUOUS.md`, plus its separate `./scoped` wheel. Each package must have one genuine owning distribution. Keep the native Diffusers source, the Torch CUDA build and the product's strict numerical flags. The CPU tests in `scoped/tests` expect the installed packages. Run a copy of the tests outside the checkout to keep the source tree out of the installed ownership check.

Set `R` to the absolute path of this branch's `research/goal-A3`, `P` to the pinned main checkout, and `ARCHIVE` to the directory containing the original four-case `result.json` and `root-existing-fourcase-audio-LR-selection-v1.json`. The native files named by those records must remain at their original locations.

```sh
python "$R/parse_run.py" "$P" --retained "$ARCHIVE"
python -m pytest -q "$R/test_protocol.py"
python "$R/check_export.py" "$P" "$FIXTURE_RAW1" "$NEW_EXPORT_DIRECTORY"
```

The first command reads the published decision, checks the original RAW and audio bytes, and recomputes the rate means from first measurements. It never runs the separator again. `check_export.py` takes the actual one-update CPU RAW from the scoped test. It attempts to load the original packet with the released RAW-v2 reader, then checks the supported mapping on the genuine scoped owner and the released safetensors loader. A CPU pass covers its small random Qwen3 host only.

## Native collection and training

Set `--model-dir` and `--manifest-sha256` to the exact original staged Music3 model and reviewed manifest. Expose one CUDA device, set `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and run within the host's Music3 admission, memory, timeout and cleanup controls. On the shared host the handoff GPU lease is exclusive. Check entry floors again after acquiring it. Hold the lease until the owned process exits.

```sh
python "$R/native_preflight.py" --model-dir "$MODEL" --manifest-sha256 "$MANIFEST_SHA"
python "$R/run_arm.py" --stage collect --concept piano --seed 1 --out "$NEW_CACHE" --model-dir "$MODEL" --manifest-sha256 "$MANIFEST_SHA"
python "$R/run_arm.py" --stage train --concept piano --seed 1 --cache "$NEW_CACHE" --out "$NEW_RUN" --model-dir "$MODEL" --manifest-sha256 "$MANIFEST_SHA"
```

The stock `particle-slider train --interface response` lane supports the original unscoped recipe. For fresh A3 work, use the opt-in scoped owner and actual completed native teacher responses; the stock CLI rejects a scoped-init option. The owner calls the original ParticleGAN engine. Native training declares horizon 128 and exports RAW32. Quarter checkpoints retain the actual completed counts. A cache can be reused across training seeds on the same model and concept. The branch does not publish adapters or WAVs.

## Blind preference session

Each of the 20 input JSON records contains a `baseline` and a `candidate` object. Each object supplies the held-out `case` ID, `concept`, exact `caption`, `lyrics`, `training_seed`, `render_seed`, frozen positive `strength`, `sampler` identity, WAV `path` relative to the manifest, and `sha256`. Both sides must agree on all matching fields. The builder pins ten cells per concept. For zero-based index i from 0 to 9, use held-out case 1 + (i modulo 8) and training seed 1 + (i modulo 3). The builder verifies file hashes and balances left/right position. Its private key stays beside the public directory.

```sh
python "$R/listen/recipe_ab.py" build "$MATCHED_PAIRS" "$NEW_LISTEN_SESSION" --seed 3
python -m http.server --bind 127.0.0.1 --directory "$NEW_LISTEN_SESSION/public" 8903
python "$R/listen/recipe_ab.py" score "$NEW_LISTEN_SESSION/key.json" "$RESPONSES"
```

The listener opens the local session, plays both clips in full and downloads the JSONL. A complete session yields 20 unique responses. Use the existing shared listening protocol for direction and damage; the preference session here addresses only the separate 15/20 criterion. Keep listening audio and answer keys outside Git.

For a complete archived cell6 LM coverage check, run `check_retained_lm.py CORE ARCHIVE NEW_DIRECTORY`. An all-skipped frozen scorer run can exit zero. The wrapper checks each case's actual verdict.

After a native RAW32 exists, `export_native.py --raw RAW32.pt --raw-sha256 SHA --cache CACHE_DIR --out NEW_EXPORT` verifies the scoped RAW and original cache, maps the live parameter objects, checks the released safetensors loader at strengths 0/0.5/1 on a genuine teacher token sequence, and writes the tensor-name mapping and hashes. Run `render_case.py --case CASE --model-dir MODEL --out NEW_RENDER --role attached --export NEW_EXPORT --strength 0.5` under the same guards for a constant native sample. For a base or positive-caption reference, use `--role detached` or `--role reference` with zero strength and omit the export. The renderer records the product MP3 and the SHA-256 of its decoded 44.1 kHz stereo WAV. Generate both detached repeats and all attached rungs on the same case before declaring waveform OFF exactness. The research tools that read or write PCM require `soundfile==0.13.1`.

To score the sampled ladder, run `score_case.py --zero ATTACHED_ZERO --on ATTACHED_ON --detached BASE --reference POSITIVE_CAPTION --core CALIBRATED_CORE --lm-cache CACHE --out RUN/scores/development/CASE`. For piano, first run the archival interpreter from the published model authority on each decoded WAV with `measure_piano.py --source ORIGINAL_INSTRUMENT_DIRECTORY --authority ORIGINAL_MODEL_AUTHORITY_JSON --wav CLIP --out NEW_JSON`. Pass the two output files in OFF, ON order to `--piano-measurements`. This CPU-only measurement uses the original fixed HTDemucs6S source, weight, runtime, separation settings and descriptor. The scorer verifies every WAV hash, the frozen scorer's source hash, the calibrated 14-WAV pool after content exclusion, and the actual per-ladder verdict. Use a new output directory for each strength or schedule comparison. After all eight registered rows are present for a training seed, `parse_run.py PRODUCT --native RUN --split development` produces the seed-level raw score, complete per-caption data and pass flags. Incomplete or mixed-RAW panels raise an error.

For native timing comparisons, use `render_case.py --schedule cached-constant` and `--schedule alternating` on identical attached renders. Both set the prefill to zero. At nominal strength s the timed plan alternates min(1, 2s) with its complement to 2s. An odd final planned frame takes s. Both clips retain the planned and actually applied per-prediction gains, including the cached EOS prediction. Compare their realized dose before reporting a matched-dose effect. An early stop can leave different sums. The default `constant` uses the released sampler directly, including its nominal prefill.

The first admitted GPU0 piano collection saved both full teacher records before the host memory guard stopped the process. Their two SHA-256 values and the pinned collector, panel, runtime and manifest are in `recover_piano.py`. Use `run_arm.py --stage recover-train --partial ORIGINAL_PARTIAL --concept piano --seed 1 --model-dir MODEL --manifest-sha256 SHA --out NEW_RUN` to authenticate those records, re-verify the pretrained model, seal its cache and start the registered scoped seed. This operation uses the saved target and neutral tensors directly. A complete `completed.json` and its cache can be reused with the ordinary training command. A partial FULL can resume only on the same cohort and cache. Future collections save the verified native configuration before preparing teachers.

The first recovery verified all 399 pretrained tensors. Its scoped weights-only reader refused the TorchVersion subclass in the archive metadata before any training update. Use `--stage reseal-train --cache ORIGINAL_RECOVERY --partial ORIGINAL_PARTIAL` with the same seed, concept, manifest and a new output. It uses that pinned model identity and the original teacher tensors to write a new cache with the exact version string. The restricted product reader must accept the cache before training.

The selected current014 Music3 finished-audio bridge has a distinct native sampling profile. Its archived recipe SHA-256 is `56fb6c25bd196f1bcaa9b3f6deb90763c77d8bddd4c2347197005867abcdb691`. When reproducing that sampling envelope, run `render_case.py --allocator-gib 35` under an external limit of 36 GiB device memory and 28 GiB process-tree RSS. The shared host requires 47 GiB available RAM and 5 GiB free device memory throughout bounded attempts, plus the exclusive handoff and physical sampler leases. The default allocator limit is 22 GiB.

Use the A3 Python environment for the frozen effect descriptor and supply `--lm-python` with the interpreter specified in the LM scorer’s usage instructions. Set its original Whisper cache before launch. The research launcher sets the 22 GiB CUDA allocator ceiling on the leased device, then executes the original scorer bytes. Use a private measurement-cache directory. The 14 calibrated pool entries may be copied there from the original cache after matching their content hashes and model ID.
