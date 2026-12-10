"""Archived Music3 cycle28 (anima-2b-v2) audio slider on the frozen Qwen3 audio-start prefill.

Fresh fits use ``music3.joint2``; this backend keeps published cycle28 RAWs
and FULL packets replaying.
"""
import json
from pathlib import Path

import torch
from torch import nn
from particle_sliders import anima_v2_audio as audio
from particle_sliders.audio import AudioRow

from .response_binding import Music3ARResponseAdapter

MODEL = 'minimax-music3'


def attention_targets(model):
    targets = {}
    for index, layer in enumerate(model.model.layers):
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            site = getattr(layer.self_attn, name)
            if not isinstance(site, nn.Linear):
                raise ValueError(f'Expected the native Music3 attention projection {name}')
            targets[f'model.layers.{index}.self_attn.{name}'] = site
    if len(targets) != 4 * model.config.num_hidden_layers:
        raise ValueError('Incomplete Music3 attention surface')
    return targets


def identity(model, dummy=False, seed=7):
    from .native_assets import MODEL_REVISION
    result = dict(revision=MODEL_REVISION, hidden_size=model.config.hidden_size,
                  layers=model.config.num_hidden_layers)
    if dummy:
        result.update(dummy=True, seed=seed)
    return result


def verify_assets(root):
    import hashlib
    from .native_assets import LOCK
    root = Path(root)
    for name, entry in json.loads(LOCK.read_text())['files'].items():
        with (root / name).open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != entry['sha256']:
                raise ValueError('Music3 asset differs from the pinned revision: ' + name)


def build(options, audio=audio):
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM
    dummy, seed = options.get('dummy',False), options.get('seed',7)
    device = torch.device(options.get('device', 'cpu' if dummy else 'cuda:0'))
    torch.random.default_generator.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.default_generators[device.index].manual_seed(seed)
    if dummy:
        model = Qwen3ForCausalLM(Qwen3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, vocab_size=256,
            max_position_embeddings=256, attention_dropout=0., use_cache=False, attn_implementation='eager'))
        tokenizer = None
    else:
        if device.type != 'cuda':
            raise ValueError('Native Music3 requires CUDA bfloat16')
        root = Path(options['model_dir'])
        verify_assets(root)
        model = Qwen3ForCausalLM.from_pretrained(root/'language_model', local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation='eager', use_safetensors=True)
        tokenizer = AutoTokenizer.from_pretrained(root/'tokenizer', local_files_only=True)
    model.eval().requires_grad_(False).to(device)
    slider = audio.AudioSlider(attention_targets(model))
    adapter, close = audio.attach_response(slider, Music3ARResponseAdapter, model, identity(model,dummy,seed),
        checkpoint_modules=tuple(model.model.layers) if options.get('checkpointing',False) else ())
    adapter.tokenizer = tokenizer
    return adapter, close


def prepare_rows(native, options):
    from .native_binding import assemble_text, tokenize_text, assert_audio_start
    prepared = []
    for row in options['rows']:
        if options.get('dummy'):
            neutral, positive = (tuple(row[k]) for k in ('neutral_ids','positive_ids'))
        else:
            tokens = []
            for key in ('neutral','positive'):
                ids, mask = tokenize_text(native.tokenizer, assemble_text(row[key], row['lyrics']), native.model.device)
                assert_audio_start(ids,mask,native.tokenizer,where='Music3 paired prefill')
                tokens.append(tuple(ids[0][mask[0].bool()].tolist()))
            neutral,positive = tokens
        history = tuple(row.get('history_ids', ()))
        if max(len(neutral),len(positive)) + len(history) > native.model.config.max_position_embeddings:
            raise ValueError('Music3 prefill exceeds native context')
        prepared.append(native.prepare(AudioRow(neutral+history,positive+history,history_tokens=len(history))))
    return prepared


def open_slider(path, model):
    return audio.load_slider(path, attention_targets(model), MODEL, identity(model))


BACKEND, INFERENCE = audio.factories('music3-anima-v2', 4096, build, prepare_rows)
