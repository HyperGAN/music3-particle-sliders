"""Music3 integration aliases for the product-owned native implementation."""
from .native import (
    DEFAULT_MODEL, FORMAT, TARGET_REPLACE, Music3Backend, ParticleNetwork,
    Qwen3Attention, assemble_text, assert_audio_start, encode_last_hidden,
    sound_only, tokenize_text,
)

__all__ = [
    "DEFAULT_MODEL", "FORMAT", "TARGET_REPLACE", "Music3Backend",
    "ParticleNetwork", "Qwen3Attention", "assemble_text", "assert_audio_start",
    "encode_last_hidden", "sound_only", "tokenize_text",
]
