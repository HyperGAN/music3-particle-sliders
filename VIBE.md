# Train Music3 from a vibe

Use the pinned Music3 Torch 2.13.0+cu126 environment with the original staged
model, including its qualification manifest, semantic generator, transformer and
vocoder. Install the music vibe and playback extras in that environment.
[Native runtime and assets](native-torch213/README.md)

```sh
python -m pip install './native-torch213[merge,vibe]'
```

Save the local runtime options as `music3.json`. Point `model_dir` at the approved
staged snapshot. It contains `qualification-manifest.json`. The optional
`manifest` field can give the approved manifest's path explicitly.

```json
{
  "model_dir": "/models/music3-bd348f9",
  "device": "cuda:0"
}
```

Set `NANOGPT_API_KEY` and install FFmpeg in the worker environment. Use the
runtime's GPU admission settings when sharing an accelerator.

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

The trainer fits the shared RAW ParticleGAN adapter, screens checkpoints and
chooses a scalar strength on development songs. It reserves the choice before
listening on held-out songs. A confirmed run writes `outcome.json` and a
`leaderboard.md` with matched MP3s. [Shared protocol and recovery](https://github.com/HyperGAN/particle-sliders/blob/main/packages/particle-sliders-vibe/README.md#train-and-replay-a-music-vibe)

```sh
particle-music-vibe replay --model minimax-music3 --options music3.json \
  --outcome runs/piano/outcome.json --out reference.mp3
```
