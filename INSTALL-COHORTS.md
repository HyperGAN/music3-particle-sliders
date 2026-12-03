# Installation cohorts

Install this checkout in a fresh Python 3.11 or later environment. It pins core
0.16.0 at `317e0c1c1a234db5d440ab3fad97f50b62e0a04b`, ParticleGAN 0.16.0
and PyTorch 2.13 or newer.

```sh
python -m pip install '.[response-fixture,test]'
```

Native AR responses use the explicit continuous penalty domain. Read [current native setup](NATIVE-CONTINUOUS.md).

The [Torch 2.13.0+cu126 package](native-torch213/README.md) pins the CUDA wheel
and provides an offline check for the staged model.

Replay older FULL/RAW artifacts from the matching product revision and environment.
For the previous response cohort, use [Music3 0.3.0 with ParticleGAN 0.11.1](https://github.com/HyperGAN/music3-particle-sliders/blob/3605caf34ebed0d7ee67c52e10bde365fb3d05ab/INSTALL-COHORTS.md).
The [earlier installation guide](https://github.com/HyperGAN/music3-particle-sliders/blob/f23889b4fafd6a63efaff2ceeb7fc4c312f9f5d6/INSTALL-COHORTS.md)
records the source and dependency pins for prior artifacts.
