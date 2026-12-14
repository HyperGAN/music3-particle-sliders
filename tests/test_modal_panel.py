"""Authenticate the offline fit and attached replay measurements against the exact workload."""

import hashlib
import json
from pathlib import Path

from music3 import native_assets


DOCS = Path(__file__).resolve().parents[1] / 'docs'


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(name):
    return json.loads((DOCS / name).read_text())


def test_modal_job_covers_joint2_and_the_full_acoustic_workload():
    prompt_panel = read('modal-prompts.json')
    catalog = read('modal-boxes.json')
    assert catalog['schema'] == 'particle-slider-modal-boxes-v1'
    model = 'minimax-music3'
    assert list(catalog['profiles']) == [model]
    profile = catalog['profiles'][model]
    box, w, m = (profile[k] for k in ('box', 'workload', 'measurement'))
    assert box == dict(gpu='A10', cpu=1, memory=7168)
    assert m['schema'] == 'particle-slider-paired-measurement-v1'
    assert m['profile_sha256'] == digest(dict(model=model, box=box, workload=w))
    assert m['first_update_seconds'] > 0 and m['app_usd'] > 0
    assert m['backprop_timer'] == 'phase'
    assert m['worker_hour_usd'] == 1.0933
    assert abs(m['first_update_seconds'] + m['app_setup_seconds'] - m['launcher_to_first_seconds']) < .002
    assert len(bytes.fromhex(m['adapter_sha256'])) == 32
    assert w['model_revision'] == native_assets.MODEL_REVISION
    assert w['diffusers_commit'] == native_assets.DIFFUSERS_COMMIT
    assert w['trainer'] == 'music3-joint2' and w['formulation'] == 'particle-joint2-r16-v1'
    assert w['checkpointing'] is True and w['targets'] == 144
    assert (w['updates'], w['batch_size'], w['rank'], w['seed']) == (12, 2, 16, prompt_panel['seed'])
    assert w['panel_sha256'] == digest(prompt_panel)
    assert w['training_scenes'] == len(prompt_panel['training_lyrics']) == 2
    sample = w['sampling']
    assert sample['pairs'] == len(prompt_panel['held']) == 2 and sample['unloaded_controls'] == 1
    assert sample['adapter'] == 'particle' and sample['strength'] == 1.75
    assert (sample['steps'], sample['duration_ms'], sample['sample_rate_hz'], sample['channels']) == (30, 4000, 44100, 2)
    assert sample['max_semantic_frames'] == 100
    assert sample['reuse_frozen_lm'] is True
    assert len(bytes.fromhex(sample['decoder_sha256'])) == 32
    phases = m['phases']
    assert set(phases) == {'setup', 'training', 'attached', 'control'}
    assert all(p['seconds'] > 0 and p['device_peak_mib'] > 0 for p in phases.values())
    assert 0 < m['backprop_seconds'] < phases['training']['seconds']
    evidence = profile['evidence']
    assert evidence['screen'] == 'audio_inconclusive' and evidence['neutral_checks'] == 1
    replay = phases['attached']['seconds'] + phases['control']['seconds']
    assert abs(replay - evidence['replay_s']) < .001
    fit_and_replay = (m['backprop_seconds'] + replay) * m['worker_hour_usd'] / 3600
    assert abs(fit_and_replay - evidence['fit_replay_worker_usd']) < .000001
    assert fit_and_replay <= m['app_usd']
