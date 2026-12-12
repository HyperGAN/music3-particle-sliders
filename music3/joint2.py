"""Current Music3 audio slider: the joint2 winner on the frozen Qwen3 audio-start prefill.

Shared-net rank-16 branches on every Q/K/V/O projection with one shared
width-384 mixing net and the 256x4 bank, the joint2 comparator critic and
ParticleGAN 0.17.0 ``unified_v17``. Archived cycle28 RAWs load through
``music3.anima_v2``.
"""
from particle_sliders import joint2_audio as audio

from .anima_v2 import MODEL, attention_targets, identity, prepare_rows, verify_assets  # noqa: F401
from .anima_v2 import build as _build


def build(options):
    return _build(options, audio)


def open_slider(path, model):
    return audio.load_slider(path, attention_targets(model), MODEL, identity(model))


BACKEND, INFERENCE = audio.factories('music3-joint2', 4096, build, prepare_rows)
