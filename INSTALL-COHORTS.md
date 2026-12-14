# Installation cohorts

Install this checkout in a fresh Python 3.11 or later environment for the
`music3-joint2` backend. It pins ParticleGAN 0.18.1 and shared core 0.18.1
(`9e3a8986`). The paired game trains `particle-joint2-r16-v1` with the
`unified_v20` recipe. The same install still replays archived cycle28 RAWs
through the `music3-anima-v2` backend. An archived FULL packet resumes with the
product revision that wrote it, because its signature hashes those source files.

Paired audio RAWs from 0.18.0 still load. Each signed union and playback rack
must use one ParticleGAN release, even when two releases share a preset.
Use the original environment for source-bound training checkpoints.

```sh
python -m pip install '.[response-fixture,test]'
```

Native AR responses use the continuous penalty domain. See the
[current response example](examples/music3-response.json) and
[Vibe installation](VIBE.md).

The [historical Torch 2.13.0+cu126 package](native-torch213/README.md) pins
ParticleGAN 0.18.1 and core 0.18.1 and provides an offline check for the staged model. The
[original native setup](NATIVE-CONTINUOUS.md) describes that response cohort.

Replay source-bound FULL and response RAW packets from the matching product
revision and environment. For the paired 0.16.2 cohort, use the
[original paired release](https://github.com/HyperGAN/music3-particle-sliders/tree/80d06918551732b75e337013ca44d1859087e52c).
For the previous response cohort, use [Music3 0.3.0 with ParticleGAN 0.11.1](https://github.com/HyperGAN/music3-particle-sliders/blob/3605caf34ebed0d7ee67c52e10bde365fb3d05ab/INSTALL-COHORTS.md).
The [earlier installation guide](https://github.com/HyperGAN/music3-particle-sliders/blob/f23889b4fafd6a63efaff2ceeb7fc4c312f9f5d6/INSTALL-COHORTS.md)
records the source and dependency pins for prior artifacts.
