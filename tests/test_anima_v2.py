"""The archived cycle28 audio profile: FULL continuation and both RAW exports still agree."""
import torch

from particle_sliders import anima_v2_audio as audio
from particle_sliders.anima_v2 import PairedFormCritic, pair_condition
from particle_sliders.inference import open_inference
from particle_sliders.lifecycle import SessionConfig, read_packet
from music3 import anima_v2 as host


def test_two_updates_and_native_replay(tmp_path):
    rows = [dict(neutral_ids=[10,45,3], positive_ids=[50,31,3]), dict(neutral_ids=[11,37,3], positive_ids=[123,7,3])]
    config = SessionConfig(host.BACKEND.name, "native-audio-test", dummy=True,
        rows=rows, steps=2, seed=17, batch=2, formulation="anima-2b-v2")
    full = tmp_path / "training.pt"
    raw = tmp_path / "raw.pt"
    weights = tmp_path / "slider.safetensors"
    with host.BACKEND.open(config) as run:
        game = run.game
        assert game.signature["pg_version"] == "0.17.0"
        assert game.recipe.effective_critic_formulation == "unified_v17"
        assert game.prior.z is game.backend.slider.particles
        assert tuple(game.prior.z.shape) == (256, 4)
        assert isinstance(game.critic, PairedFormCritic)
        assert game.sigma == .15 and game.response_scale == 1.
        row = game.rows[0]
        torch.testing.assert_close(game.provider.conditions(torch.tensor([0])),
                                   pair_condition(row.target, row.neutral))
        run.train(stop_after=1)
        run.checkpoint(full)
        run.train()
        expected = game.export_state_dict()["network"]

    with host.BACKEND.open(config) as run:
        run.restore(read_packet(full))
        run.train()
        assert all(torch.equal(v, expected[k]) for k,v in run.game.network.state_dict().items())
        row = run.game.rows[0].row
        edited = run.game.backend._response(row.neutral_ids, scale=1.).detach()
        base = run.game.backend._response(row.neutral_ids, scale=0.).detach()
        assert not torch.equal(edited, base)
        run.export_inference(raw)
        audio.write_slider(run, weights, host.MODEL)

    with open_inference(raw, backend=host.INFERENCE, operation="response") as session:
        assert torch.equal(edited, session.response(ids=list(row.neutral_ids)))
        assert torch.equal(base, session.response(ids=list(row.neutral_ids), strength=0.))
        native = session.binding.audio_native
        with native.network.scaled(0.), audio.load_slider(weights, host.attention_targets(native.model),
                host.MODEL, native.model_identity) as slider, slider.scaled(1.):
            assert torch.equal(edited, native._hidden(row.neutral_ids).float())


def test_historical_safetensors_replays_without_opening_old_training_factory(tmp_path):
    from music3.native_binding import Music3Backend, ParticleNetwork
    from music3.sample import _single_native

    source = Music3Backend(dummy=True, device="cpu")
    network = ParticleNetwork(source.model)
    with torch.no_grad():
        for layer in network.network.unet_loras:
            layer.lora_up.weight.normal_(std=.004)
    path = tmp_path / "old.safetensors"
    network.save(path, {"dummy": True, "model_identity": source.identity})
    host = Music3Backend(dummy=True, device="cpu")
    ids = torch.tensor([[12, 24, 31]])
    mask = torch.ones_like(ids)
    before = host.hidden(ids, mask).clone()
    with _single_native(host.model, path, host.identity) as loaded, loaded.scaled(1.):
        assert not torch.equal(before, host.hidden(ids, mask))
    assert torch.equal(before, host.hidden(ids, mask))
