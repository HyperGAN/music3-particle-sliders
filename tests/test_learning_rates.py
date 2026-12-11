"""LR controls bind actual shared optimizers and exact continuation."""
import pytest
from music3.learning_rates import recipe_overrides


@pytest.mark.parametrize('key', ['lr', 'd_lr_mult', 'prior_lr_mult'])
@pytest.mark.parametrize('value', [True, False, 0, -1, float('nan'), float('inf'), '0.001'])
def test_invalid_rates(key, value):
    with pytest.raises(ValueError):
        recipe_overrides(**{key: value})


def test_optional_rates_keep_preset_defaults():
    assert recipe_overrides() == {}


def configuration(tmp_path, **rates):
    from particle_sliders.lifecycle import SessionConfig
    return SessionConfig('music3','lr-controls-v1',dummy=True,width=32,steps=4,batch=2,seed=7,**rates)


def test_actual_rates_and_exact_resume(tmp_path):
    import torch
    from particle_sliders.response import open_response
    from particle_sliders.lifecycle import CheckpointError, SessionConfig
    torch.set_num_threads(1)
    config=configuration(tmp_path,lr=2e-5,d_lr_mult=3,prior_lr_mult=4)
    with open_response(config) as full:
        game=full.game
        # ParticleGAN 0.17.0's DEFAULT_RECIPE is unified_v19; Music3 keeps its
        # stock unified_v17 preset.
        from particlegan.recipes import get_recipe
        from music3.lifecycle import DEFAULT_PRESET
        assert DEFAULT_PRESET == 'unified_v17'
        assert game.recipe == get_recipe(
            DEFAULT_PRESET, batch_size=2, total_steps=4, num_particles=128, z_dim=4,
            lr=2e-5, d_lr_mult=3, prior_lr_mult=4)
        assert full.ema.values is None
        assert (game.recipe.lr,game.recipe.d_lr_mult,game.recipe.prior_lr_mult)==(2e-5,3,4)
        for group in game.opt_g.param_groups:
            for parameter in group['params']:
                assert group['lr']==pytest.approx(8e-5 if parameter is game.prior.z else 2e-5)
        assert all(group['lr']==pytest.approx(6e-5) for group in game.opt_d.param_groups)
        full.train()
        expected=full.checkpoint()['sha256']
        full.export_inference(tmp_path/'native.pt')
    with open_response(config) as partial:
        partial.train(stop_after=2)
        packet=partial.checkpoint()
    with open_response(config) as resumed:
        resumed.restore(packet)
        resumed.train()
        assert resumed.checkpoint()['sha256']==expected
    changed=SessionConfig(config.backend,config.cohort,**{**config.options,'lr':3e-5})
    with open_response(changed) as other:
        with pytest.raises(CheckpointError):
            other.restore(packet)
    assert not torch.cuda.is_initialized()
