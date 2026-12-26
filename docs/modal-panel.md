# MiniMax-Music3 through stereo playback on Modal

Two private trials on 14 December 2026 completed with **one A10, one
physical CPU core and a 7 GiB host limit**. The smaller 3, 4 and 6 GiB
attempts did not finish the full playback pipeline within their timeouts.
The reference timing below uses a prepared image. The earlier L40S run
with 10 GiB took 171.30 seconds to prepare the app, another 65.86 seconds
to the first update and $0.09675313 total. Compare warm and cold starts
separately.

Use the [exact workload](modal-boxes.json) with the runner's paired plan.
The [two teaching captions and two held prompts](modal-prompts.json) are
bound to the profile by their SHA-256 digest. The measured job used the
native BF16 Qwen3 language model, two training rows, 12 Joint2 updates,
rank 16, gradient checkpointing and 144 attention projections. It retained
the frozen model, removed the training hooks, reloaded the saved RAW
and generated matched clips at strengths 0 and 1.75. One additional
unloaded take matched its zero control byte for byte.

| Measured interval | Seconds |
| --- | ---: |
| App preparation with the existing image | 1.92 |
| Submission to first completed update | 59.78 |
| Launcher to first completed update | 61.70 |
| Teacher preparation including model loading | 42.19 |
| Optimizer loop | 36.16 |
| Controls including one unloaded take | 27.88 |
| Active takes and shared replay setup | 47.65 |

Startup overlaps the timed phases. **$0.05132559** was the whole app's
metered cost before credits, including all five takes. Each went through
100 semantic frames, 30 flow steps and the vocoder, producing 176,128 stereo
samples per channel at 44.1 kHz. Sampled device usage peaked at 18,375 MiB.
This value includes resident models and may miss short spikes. The host
limit is the Modal setting. File mappings during loading can put process
RSS above it.

Both active waveforms changed. Neither held-out clip showed a consistent
move from quiet piano toward heavy metal across the AST and CLAP checks.
The panel establishes capacity. Longer songs, different lyrics, larger
batches and alternative runtimes require their own measurements.

## Worker cost through saved slider replay

The 14 December 2026 measurements use the actual app charge for the complete job.
The fit and replay estimates use the recorded GPU, CPU and RAM cost per hour,
multiplied by the interval in seconds and divided by 3,600. Both estimates
are already included in the app charge.

| Profile | GPU, host GiB | App setup + time to first update | Fit USD | Replay USD | App USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `minimax-music3` | A10, 7 | 61.704 s | 0.01098 | 0.02294 | 0.05133 |

Fit covers the recorded training loop and its internal setup.
Replay includes matched controls and generation with the saved particle adapter.
The startup column includes this app’s setup. Any separate weight preparation
job has its own duration and cost.
