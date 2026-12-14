# MiniMax-Music3 through stereo playback on Modal

One private trial finished on **one L40S, one physical CPU core and a 10 GiB
host limit** on 14 December 2026. These are the smallest settings that
completed this particular panel in the trial. A repeat on an A10 with a
3 GiB host limit completed training and the semantic stage, then hit its
310-second timeout while loading the acoustic stage. Both GPU and host
memory changed. The timeout cannot isolate a cause.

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
| Cold app preparation including the verified image | 171.30 |
| Submission to first completed update | 65.86 |
| Launcher to first completed update | 237.16 |
| Teacher preparation including model loading | 49.27 |
| Optimizer loop | 30.42 |
| Controls including one unloaded take | 17.51 |
| Active takes and shared replay setup | 39.80 |

Startup overlaps the timed phases. **$0.09675313** was the whole app's
metered cost before credits, including all five takes. Each went through
100 semantic frames, 30 flow steps and the vocoder, producing 176,128 stereo
samples per channel at 44.1 kHz. Sampled device usage peaked at 18,608 MiB.
This value includes resident models and may miss short spikes. The host
limit is the Modal setting. File mappings during loading can put process
RSS above it.

Both active waveforms changed, but the direction from quiet piano toward
heavy metal remains unresolved. With matched RMS, the AST metal-minus-piano
score fell on one prompt and rose on the other. This small instrumental
panel establishes capacity. Longer songs, different lyrics, larger batches
and alternative runtimes require their own measurements.

## Worker cost through saved slider replay

The 14 December 2026 measurements use the actual app charge for the complete job.
The fit and replay estimates use the recorded GPU, CPU and RAM cost per hour,
multiplied by the interval in seconds and divided by 3,600. Both estimates
are already included in the app charge.

| Profile | GPU, host GiB | App setup + time to first update | Fit USD | Replay USD | App USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `minimax-music3` | L40S, 10 | 237.157 s | 0.01789 | 0.03371 | 0.09675 |

Fit covers the recorded training loop and its internal setup.
Replay includes matched controls and generation with the saved particle adapter.
The startup column includes this app’s setup. Any separate weight preparation
job has its own duration and cost.
