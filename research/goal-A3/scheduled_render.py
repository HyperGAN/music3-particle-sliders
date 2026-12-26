"""Bind one Music3 schedule to the native semantic stage of a research render."""
from contextlib import contextmanager
from unittest.mock import patch

from music3 import sample, scheduled_semantic


def frame_strengths(mode, strength, count):
    if mode not in ("cached-constant", "alternating") or not 0 <= strength <= 1 or count < 1:
        raise ValueError("Unknown native strength schedule or range")
    if mode == "cached-constant":
        return [0.0] + [strength] * count
    high = min(1.0, 2 * strength)
    low = 2 * strength - high
    # Match the total gain on every full pair and on an odd planned last frame.
    return [0.0] + [high, low] * (count // 2) + ([strength] if count % 2 else [])


@contextmanager
def bind(mode, trace):
    """In one CLI process, replace only the constant semantic call for an attached safetensors export."""
    def semantic(root, device, artifact, options, scene, alpha, seconds):
        import torch
        from diffusers.modular_pipelines.minimax_music3.modular_blocks_minimax_music3 import MiniMaxMusic3SemanticGenerationStep

        pipe = sample._stage(root, device, MiniMaxMusic3SemanticGenerationStep)
        host = pipe.language_model
        identity = dict(model_dir=str(root), hidden_size=host.config.hidden_size, num_layers=host.config.num_hidden_layers)
        count = scheduled_semantic._max_frames(pipe, seconds)
        plan = frame_strengths(mode, alpha, count)
        with sample._single_native(host, artifact, identity) as network:
            state, applied = scheduled_semantic.generate(
                pipe, scale_adapter=network.scaled, audio_duration=seconds, step_gains=plan,
                prompt=scene["prompt"], lyrics=scene["lyrics"], generator=torch.Generator(device).manual_seed(scene["seed"]),
                output_type="pt")
        if list(applied) != plan[:len(applied)] or not applied:
            raise ValueError("Actual semantic strengths differ from the declared prefix")
        trace.update(planned=plan, applied=list(applied), realized_total=sum(applied))
        return state

    with patch.object(sample, "_semantic", semantic):
        yield
