"""The joint2 winner: fresh native audio fits, RAW replay, and format dispatch beside archived cycle28."""
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from particle_sliders import anima_v2_audio, joint2_audio
from particle_sliders.joint2 import PROFILE, JointComparatorCritic, SharedNetProjection, pair_condition
from music3 import joint2 as host


def fake_music3(layers=2, width=16, seed=3):
    """A pure-torch stand-in with the native Qwen3 attention surface Music3 binds."""
    torch.manual_seed(seed)
    attn = [SimpleNamespace(**{name: nn.Linear(width, width, bias=False).requires_grad_(False)
                               for name in ("q_proj", "k_proj", "v_proj", "o_proj")}) for _ in range(layers)]
    return SimpleNamespace(model=SimpleNamespace(layers=[SimpleNamespace(self_attn=a) for a in attn]),
                           config=SimpleNamespace(hidden_size=width, num_hidden_layers=layers))


def response(model, x):
    total = torch.zeros_like(x)
    for layer in model.model.layers:
        a = layer.self_attn
        total = total + a.o_proj(a.q_proj(x) + a.k_proj(x) + a.v_proj(x))
    return total


def write_raw(audio, slider, path, model, *, version=None):
    from safetensors.torch import save_file
    version = version or audio.profile.PG_VERSION
    record = dict(format=audio.FORMAT, model=host.MODEL, formulation=audio.profile.geometry(pg_version=version),
                  base=host.identity(model), targets=slider.targets, completed_steps=1,
                  pg_version=version)
    state = {k: v.detach().float().contiguous() for k, v in slider.state_dict().items()}
    save_file(state, str(path), metadata={"audio_slider": json.dumps(record, sort_keys=True)})


def test_fresh_slider_is_the_shared_net_winner():
    model = fake_music3()
    slider = joint2_audio.AudioSlider(host.attention_targets(model))
    try:
        layers = list(slider.adapters.values())
        assert len(layers) == 8 and all(isinstance(layer, SharedNetProjection) for layer in layers)
        assert {id(layer.net) for layer in layers} == {id(slider.net)}
        assert tuple(slider.particles.shape) == (256, 4)
        x = torch.randn(3, 16)
        base = response(model, x)
        with slider.scaled(1.):
            assert torch.equal(base, response(model, x))
    finally:
        slider.close()


@pytest.mark.parametrize("audio", [joint2_audio, anima_v2_audio], ids=["joint2", "cycle28"])
def test_paired_raw_dispatch_loads_both_formats(tmp_path, audio):
    from music3.merge import is_cycle28, open_paired, paired_profile, _identity
    model = fake_music3()
    source = audio.AudioSlider(host.attention_targets(model))
    try:
        with torch.no_grad():
            for layer in source.adapters.values():
                layer.up.weight.normal_(std=.05)
        x = torch.randn(3, 16)
        with source.scaled(1.):
            edited = response(model, x)
    finally:
        source.close()
    path = tmp_path / "slider.safetensors"
    write_raw(audio, source, path, model)
    assert is_cycle28(path)
    assert paired_profile(path)[0] is audio
    assert _identity(path, host.MODEL)["format"] == audio.FORMAT
    base = response(model, x)
    with open_paired(path, model) as slider:
        with slider.scaled(1.):
            assert torch.equal(edited, response(model, x))
        assert torch.equal(base, response(model, x))
    assert torch.equal(base, response(model, x))


@pytest.mark.parametrize("audio", [joint2_audio, anima_v2_audio], ids=["joint2", "cycle28"])
def test_previous_release_replays_but_cannot_merge_with_current(tmp_path, audio):
    pytest.importorskip("particle_slider_merging.union")
    from music3.merge import _identity, calibrated, merge, open_paired

    model = fake_music3()
    source = audio.AudioSlider(host.attention_targets(model))
    source.close()
    old, current = tmp_path / "old.safetensors", tmp_path / "current.safetensors"
    write_raw(audio, source, old, model, version="0.18.0")
    write_raw(audio, source, current, model)
    assert _identity(old, host.MODEL)["pg_version"] == "0.18.0"
    with open_paired(old, model) as slider, slider.scaled(1.):
        assert torch.isfinite(response(model, torch.randn(3, 16))).all()
    with pytest.raises(ValueError, match="ParticleGAN release"):
        calibrated([(old, 1.), (current, 1.)])
    with pytest.raises(ValueError, match="cohorts differ"):
        merge(dict(model=host.MODEL, output=str(tmp_path / "mixed.safetensors"),
                   sources=[dict(path=str(path), weight=1.) for path in (old, current)]))


def test_two_updates_and_native_replay(tmp_path):
    pytest.importorskip("transformers")
    from particle_sliders.inference import open_inference
    from particle_sliders.lifecycle import SessionConfig, read_packet

    rows = [dict(neutral_ids=[10,45,3], positive_ids=[50,31,3]), dict(neutral_ids=[11,37,3], positive_ids=[123,7,3])]
    config = SessionConfig(host.BACKEND.name, "native-audio-joint2-test", dummy=True,
        rows=rows, steps=2, seed=17, batch=2, formulation=PROFILE)
    full = tmp_path / "training.pt"
    raw = tmp_path / "raw.pt"
    weights = tmp_path / "slider.safetensors"
    with host.BACKEND.open(config) as run:
        game = run.game
        assert game.signature["pg_version"] == "0.18.1"
        assert game.recipe.effective_critic_formulation == "unified_v20"
        assert game.prior.z is game.backend.slider.particles
        assert tuple(game.prior.z.shape) == (256, 4)
        assert isinstance(game.critic, JointComparatorCritic)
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
        joint2_audio.write_slider(run, weights, host.MODEL)

    with open_inference(raw, backend=host.INFERENCE, operation="response") as session:
        assert torch.equal(edited, session.response(ids=list(row.neutral_ids)))
        assert torch.equal(base, session.response(ids=list(row.neutral_ids), strength=0.))
        native = session.binding.audio_native
        with native.network.scaled(0.), joint2_audio.load_slider(weights, host.attention_targets(native.model),
                host.MODEL, native.model_identity) as slider, slider.scaled(1.):
            assert torch.equal(edited, native._hidden(row.neutral_ids).float())


def test_music_vibe_exports_checkpoint_and_applies_each_source_dose(tmp_path):
    pytest.importorskip("transformers")
    pytest.importorskip("particle_sliders_vibe")
    from functools import partial
    from particle_sliders import calibration
    from particle_sliders_vibe import write_json
    from particle_sliders_vibe.music_native import train_raw, write_candidate
    from music3.merge import calibrated
    from music3.vibe import teacher_rows

    selected = [dict(case=dict(neutral="folk pop", lyrics="By the river"), winner=dict(caption="piano pop"))]
    assert teacher_rows(selected) == [dict(neutral="folk pop", positive="piano pop", lyrics="By the river")]
    rows = [dict(neutral_ids=[10, 45, 3], positive_ids=[50, 31, 3]),
            dict(neutral_ids=[11, 37, 3], positive_ids=[123, 7, 3])]
    write_json(tmp_path / "fit-inputs.json", {"rows": rows})
    checkpoints = train_raw(tmp_path, host.BACKEND.name, dict(dummy=True, formulation=PROFILE),
                            rows, 2, 17, lambda *_: None, open_fit=host.BACKEND.open,
                            export=partial(write_candidate, model=host.MODEL))
    assert [row["step"] for row in checkpoints] == [1, 2]
    raw = tmp_path / checkpoints[0]["path"]
    assert joint2_audio.read_record(raw)["completed_steps"] == 1
    for fields in (
        calibration.calibrate(.5, method="music-development-search"),
        calibration.calibrate(.5, method="music-development-only", gain=.3, intact=True,
                              sweep=[[.25, .1], [.5, .3], [.75, .2], [1., None]]),
    ):
        serving = calibration.stamp(raw, tmp_path / (fields["alpha_detail"]["method"] + ".safetensors"), fields)
        assert calibrated([(raw, 1.), (serving, -.5)]) == [(raw, 1.), (serving, -.25)]
