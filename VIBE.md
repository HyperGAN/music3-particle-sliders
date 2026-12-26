# Train Music3 from a vibe

Use a Music3 Torch 2.13.0 CUDA environment with the original staged model,
including its semantic generator, transformer and
vocoder. Install the current product with its Vibe and playback extras.

```sh
python -m pip install '.[merge,vibe,native-source]'
```

Save the local runtime options as `music3.json`. Point `model_dir` at the approved
staged snapshot. Joint2 verifies the native files using the packaged byte lock.
The legacy response backend also requires a qualification manifest.

```json
{
  "model_dir": "/models/music3-bd348f9",
  "device": "cuda:0"
}
```

Set `NANOGPT_API_KEY` and install FFmpeg in the worker environment. Use the
runtime's GPU admission settings when sharing an accelerator. The writer receives
your brief and the judge hears the generated songs. Start with one description.

```sh
music3-vibe-train --model-dir "$MODEL_DIR" --vibe "warm brushed drums" --out runs/brushes
```

The shared CLI accepts the same brief and a JSON file of local options.

```sh
particle-music-vibe train --model minimax-music3 --options music3.json \
  --vibe 'Intimate acoustic piano with clearly articulated notes' --out runs/piano
```

The writer proposes different original songs and multiple captions per song.
The collector renders all eligible treatments against the same lyrics and
seed and listens for the desired effect, preserved context and intact audio.
It keeps the caption that produced the selected clip. Music3's trainer freezes
the native hidden response at the audio-start token for that exact caption
and lyric pair. The prefill is deterministic. The sampled seed remains in the
teacher receipt, and playback uses the original semantic and acoustic stages.

For fresh fits, Export v2 tests a correction to the final up projections
using those frozen training responses. The full checkpoint and earlier
snapshots stay unchanged. Keep `slider.safetensors.export-v2.json` beside
the delivered slider. It binds the file digest to the accepted correction
or the decision to keep the original weights (`identity`). Use that slider
at the selected strength as the teacher for distillation.

The trainer compares strengths 0.25, 0.5, 0.75 and 1 against Off on the same
development songs at the final checkpoint. The largest mean gain among intact
settings wins. Ties go to the lower strength. Playback at 1× applies that choice.

The trainer saves fresh Off and On MP3s without sending them to the judge.
It verifies that `slider.safetensors` reproduces the first On sample at 1×.
`outcome.json` records the selection and `leaderboard.md` links the samples.
Signed merges preserve the individual source doses.
[Shared protocol and recovery](https://github.com/HyperGAN/particle-sliders/blob/develop/packages/particle-sliders-vibe/README.md#train-and-replay-a-music-vibe)

```sh
particle-music-vibe replay --model minimax-music3 --options music3.json \
  --outcome runs/piano/outcome.json --out reference.mp3
```
