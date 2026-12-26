"""Export a validated scoped inference owner using the released Music3 safetensors writer.

The caller supplies open_inference with its authenticated RAW and exact component factory.
The check uses the same original host before, during and after released-loader attachment.
"""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from music3 import sample
from music3_scoped import file_pin, open_inference
from music3_scoped.util import read_packet


def require_identical(left, right):
    if set(left) != set(right):
        raise ValueError("Different tensor names")
    for name, a in left.items():
        b = right[name]
        if (a.dtype != torch.float32 or a.dtype != b.dtype or a.shape != b.shape or
                not torch.equal(a.cpu(), b.cpu())):
            raise ValueError(f"Different tensor dtype, shape or value: {name}")


@torch.no_grad()
def hidden(model, ids):
    tokens = torch.tensor([ids], device=next(model.parameters()).device)
    return model.model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                       use_cache=False).last_hidden_state[:, -1].detach().float().cpu()


def export(raw_pin, dest, *, component_factory, owner_admission, ids):
    """Return exact tensor, OFF and ON parity for one supplied unpadded context."""
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=False)
    path = dest/"adapter.safetensors"
    packet = read_packet(raw_pin)
    with open_inference(raw_pin, component_factory=component_factory, owner_admission=owner_admission) as owner:
        model = owner.model
        config = owner.config
        require_identical(packet["network"], owner.network.state_dict())
        sampler_identity = dict(model_dir=config.get("model_dir"), hidden_size=model.config.hidden_size,
                                num_layers=model.config.num_hidden_layers)
        probes = {alpha: owner.response(ids=ids, strength=alpha, seed=config["seed"]).detach().cpu()
                  for alpha in (0., 0.5, 1.)}
        # The scoped core indexes trainables; the released binding uses target-specific
        # names. Match the live Parameter objects owned by both views, never tensor order.
        targets = {id(param): name for name, param in owner.slider.named_parameters()}
        mapping = {name: targets[id(param)] for name, param in owner.network.named_parameters()}
        if set(mapping) != set(packet["network"]) or set(mapping.values()) != set(targets.values()):
            raise ValueError("Incomplete mapping between scoped and released trainables")
        portable = {mapping[name]: value for name, value in packet["network"].items()}
        buffers = dict(owner.slider.named_buffers())
        if not buffers or any(not name.endswith(".alpha") or value.numel()!=1 or value.item()!=8.0
                              for name, value in buffers.items()):
            raise ValueError("Unknown fixed field in released checkpoint")
        portable.update({name:value.detach().cpu().clone() for name,value in buffers.items()})
        require_identical(portable, owner.slider.state_dict())
        owner.slider.save(path, dict(model_identity=sampler_identity, scoped_raw_sha256=raw_pin.sha256,
                                     completed_steps=owner.completed_steps, selection="raw", ema_decay=None))
        require_identical(portable, load_file(str(path), device="cpu"))
    model.eval()
    base = hidden(model, ids)
    if not torch.equal(base, probes[0.]):
        raise ValueError("Scoped OFF differs from detached host")
    with sample._single_native(model, path, sampler_identity) as released:
        require_identical(portable, released.state_dict())
        for alpha, expected in probes.items():
            with released.scaled(alpha):
                if not torch.equal(expected, hidden(model, ids)):
                    raise ValueError(f"Released loader readout differs at {alpha}")
    if not torch.equal(base, hidden(model, ids)):
        raise ValueError("Released-loader detach changed the base readout")
    receipt = dict(scoped_raw_sha256=raw_pin.sha256, safetensors_sha256=file_pin(path).sha256,
                   tensors_checked=len(packet["network"]), lane=config["lane"], checked_strengths=list(probes),
                   complete_tensor_state_equal=True, base_hidden_equals_zero=True,
                   on_hidden_changed=not torch.equal(base, probes[1.]), waveform_parity=None)
    (dest/"mapping.json").write_text(json.dumps(dict(trainables=mapping, fixed_alpha=sorted(buffers)), sort_keys=True))
    receipt["mapping_sha256"] = file_pin(dest/"mapping.json").sha256
    receipt["fixed_alpha_buffers"] = len(buffers)
    (dest/"export-check.json").write_text(json.dumps(receipt, indent=2))
    return receipt
