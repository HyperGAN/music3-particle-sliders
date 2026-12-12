from copy import deepcopy

import pytest
import torch

from music3.merge import MODEL, attach, merge, open_merged
from music3.native_binding import Music3Backend, ParticleNetwork


def write_union(paths, weights, output):
    return merge({"model": MODEL, "sources": [{"path": str(p), "weight": w}
                 for p, w in zip(paths, weights, strict=True)], "output": str(output), "options": {}})


def test_native_rack_reload_signed_targets_and_restore(tmp_path):
    torch.manual_seed(38)
    host = Music3Backend(dummy=True)
    x = torch.randn(2, 5, 32)
    expected = host.model.attention.proj(x)
    deltas, sources = [], []
    for seed in [17, 19]:
        bare = deepcopy(host.model)
        torch.manual_seed(seed)
        slider = ParticleNetwork(bare)
        with torch.no_grad():
            for projection in slider.network.unet_loras:
                projection.lora_up.weight.normal_()
        with slider.scaled(1):
            deltas.append(bare.attention.proj(x) - expected)
        path = tmp_path / f"source-{seed}.safetensors"
        slider.save(path, {"model_identity": host.identity})
        sources.append(path)
    artifact = tmp_path / "combined.safetensors"
    receipt = write_union(sources, [-.5, 1.3], artifact)
    assert receipt["leaf_count"] == 2
    before = torch.get_rng_state()
    with attach(host.model, artifact, model_identity=host.identity) as slider:
        for alpha in (0., .5, 1.):
            with slider.scaled(alpha):
                torch.testing.assert_close(host.model.attention.proj(x),
                    expected + alpha * (-.5 * deltas[0] + 1.3 * deltas[1]), rtol=1e-5, atol=1e-6)
        assert all(d.abs().max() > .01 for d in deltas)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(host.model.attention.proj(x), expected)
    with open_merged(artifact, operation="response", options={"dummy": True}) as session:
        first = session.response(ids=[1, 3], strength=1.)
        assert first.shape == (1, 32)
        assert not torch.equal(first, session.response(ids=[1, 3], strength=0.))


def test_native_rejects_different_model_identities(tmp_path):
    host = Music3Backend(dummy=True)
    slider = ParticleNetwork(host.model)
    original, different = (tmp_path / name for name in ("a.safetensors", "b.safetensors"))
    slider.save(original, {"model_identity": host.identity})
    slider.save(different, {"model_identity": dict(host.identity, fixture="different")})
    out = tmp_path / "out.safetensors"
    with pytest.raises(ValueError, match="cohort"):
        write_union([original, different], [1., 1.], out)
    assert not out.exists()


def test_response_raw_rack_preserves_native_projection_deltas(tmp_path):
    from particle_sliders.response import open_response
    from particle_sliders.inference import open_inference
    from test_response_proposal import config

    paths = []
    with open_response(config(checkpointing=False)) as run:
        # Independently routed adapter leaves on the same frozen Qwen.
        for idx in (1, 2):
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                torch.manual_seed(idx)
                for module in run.game.backend.slider.network.unet_loras:
                    module.lora_up.weight.normal_(0., .05)
                run.game.backend.slider.particles.normal_()
            paths.append(tmp_path / f"source-{idx}.pt")
            run.export_inference(paths[-1], selection="raw")

    artifact = tmp_path / "saved.safetensors"
    write_union(paths, [-.4, 1.2], artifact)
    x = torch.ones(2, 3, 32)
    deltas = []
    for path in paths:
        with open_inference(path, options={"device":"cpu"}, operation="response") as native:
            slider = native.binding.network._scale_context.__self__
            proj = slider.network.unet_loras[0]
            with slider.scaled(1.), torch.no_grad():
                base = proj.org_forward(x)
                deltas.append(proj.forward(x) - base)
    with open_merged(artifact, operation="response", options={"device":"cpu"}) as native:
        slider = native.binding.network._scale_context.__self__
        proj = slider.network.unet_loras[0]
        for alpha in (0., .5, 1.):
            with slider.scaled(alpha), torch.no_grad():
                torch.testing.assert_close(proj.forward(x), base + alpha * (-.4*deltas[0] + 1.2*deltas[1]),
                                           rtol=1e-5, atol=1e-6)
        assert not torch.equal(native.response(ids=[11, 13, 17], strength=1.),
                               native.response(ids=[11, 13, 17], strength=0.))
