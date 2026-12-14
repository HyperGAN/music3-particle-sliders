"""Verified single-file unions of Music3 routed language-model adapters."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from pathlib import Path
import json
import zipfile

import torch
from torch import nn
from torch.nn import functional as F
from safetensors import safe_open

from .native_binding import FORMAT, TARGET_REPLACE, Music3Backend, ParticleNetwork, sound_only

MODEL = "minimax-music3"
BACKENDS = ("music3",)


def calibrated(leaves):
    """Apply each source's listening dose once, preserving signed merge weights."""
    from particle_sliders.calibration import read_calibration, read_record

    result = []
    release = None
    for path, weight in leaves:
        _, record = read_record(path, "audio_slider")
        version = record.get("pg_version")
        if not version or (release is not None and release != version):
            raise ValueError("Audio adapters in one rack must share a ParticleGAN release")
        release = version
        result.append((path, read_calibration(record, warn=False).dose(weight)))
    return result


def is_cycle28(path):
    """True for a paired audio RAW: the current joint2 format or an archived cycle28 one."""
    if zipfile.is_zipfile(path):
        return False
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return "audio_slider" in (f.metadata() or {})


def paired_profile(path):
    """(core audio module, Music3 host module) that own a paired audio RAW, chosen by its recorded format."""
    from particle_sliders import anima_v2_audio, joint2_audio
    with safe_open(str(path), framework="pt", device="cpu") as f:
        fmt = json.loads((f.metadata() or {})["audio_slider"]).get("format")
    if fmt == joint2_audio.FORMAT:
        from . import joint2 as host
        return joint2_audio, host
    if fmt == anima_v2_audio.FORMAT:
        from . import anima_v2 as host
        return anima_v2_audio, host
    raise ValueError("Unsupported Music3 paired audio RAW format")


def open_paired(path, model):
    return paired_profile(path)[1].open_slider(path, model)


def _native_file(path):
    """Read all native leaves and derive the same projection schema used by ParticleNetwork.load."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        record = json.loads((handle.metadata() or {}).get("conceptmod", "{}"))
        header = dict(format=FORMAT, rank=8, alpha=8.0, particles=128, particle_dim=4,
                      bridge_width=48, router_width=16, target_replace=TARGET_REPLACE, prefix="lora_te")
        if not isinstance(record, dict) or any(record.get(k) != v for k, v in header.items()):
            raise ValueError("Expected a native Music3 routed particle export")
        sound_only(json.dumps(record, ensure_ascii=False))
        names = handle.keys()
        with torch.device("meta"):
            targets = []
            for key in names:
                if not (key.startswith("network.lora_te-") and key.endswith(".lora_down.weight")):
                    continue
                name = key.removeprefix("network.").removesuffix(".lora_down.weight")
                down = handle.get_slice(key).get_shape()
                up = handle.get_slice(f"network.{name}.lora_up.weight").get_shape()
                if len(down) != 2 or len(up) != 2 or down[0] != 8 or up[1] != 8:
                    raise ValueError("Invalid Music3 projection rank")
                targets.append((name, nn.Linear(down[1], up[0], bias=False)))
        schema = ParticleNetwork._checkpoint_schema(targets)
        if not targets or set(names) != schema.keys():
            raise ValueError("Incomplete Music3 projection state")
        state = {}
        for key, shape in schema.items():
            value = handle.get_tensor(key)
            if value.dtype != torch.float32 or tuple(value.shape) != shape or not value.isfinite().all():
                raise ValueError("Invalid Music3 particle tensor: " + key)
            if key.endswith(".alpha") and value.item() != 8:
                raise ValueError("Invalid Music3 projection alpha")
            state[key] = value
    cohort = dict(format=FORMAT, model_identity=record.get("model_identity"),
                  targets={name: [layer.in_features, layer.out_features] for name, layer in targets})
    return state, cohort


def _identity(path, model):
    if model != MODEL:
        raise ValueError("Expected the MiniMax Music3 model")
    if zipfile.is_zipfile(path):
        from particle_slider_merging.native import raw_identity
        return raw_identity(path, BACKENDS)
    if is_cycle28(path):
        record = paired_profile(path)[0].read_record(path)
        return {key: record[key] for key in ("format", "base", "model", "targets", "formulation", "pg_version")}
    return _native_file(path)[1]


def merge(request):
    from particle_slider_merging.union import write_union
    if request["model"] not in (MODEL, "music3"):
        raise ValueError("Expected the MiniMax Music3 model")
    if request.get("options"):
        raise ValueError("Music3 exact-union export accepts no fitting options")
    return write_union(dict(request, model=MODEL), validate=_identity)


def _residual(projection, template, state, particles):
    key = projection.lora_name
    down = state[f"network.{key}.lora_down.weight"].to(projection.lora_down.weight)
    up = state[f"network.{key}.lora_up.weight"].to(projection.lora_up.weight)
    bridge = deepcopy(template).requires_grad_(False).eval()
    bridge.load_state_dict({field: state[f"bridges.{key}.{field}"] for field in bridge.state_dict()})
    scale = projection.scale

    def delta(x):
        features = F.linear(x.to(down), down)
        return F.linear(bridge(features.float(), particles).to(up), up).to(x) * scale

    return delta


def _install(slider, extra_states, weights):
    from particle_slider_merging.projections import install_residuals
    clouds = [state["particles"].to(slider.particles) for state in extra_states]
    plans = []
    for projection in slider.network.unet_loras:
        template = slider.bridges[projection.lora_name]
        extra = [(weight, _residual(projection, template, state, cloud)) for weight, state, cloud
                 in zip(weights[1:], extra_states, clouds, strict=True)]
        plans.append((projection, weights[0], extra))
    return install_residuals(plans)


def _install_raw_network(network, packets, weights):
    states = [{name: packet["network"][f"weights.{i}"] for i, name in enumerate(network.names)}
              for packet in packets[1:]]
    return _install(network._scale_context.__self__, states, weights)


def _install_raw(session, packets, weights):
    return _install_raw_network(session.binding.network, packets, weights)


@contextmanager
def released_network(lm, path):
    """Open a released rank-8 safetensors on either native runtime."""
    from particle_sliders.native_lora import lora_target_plan
    from particle_sliders.restoration import native_cleanup
    restore = native_cleanup(lm)
    targets = lora_target_plan(lm, TARGET_REPLACE, prefix="lora_te", delimiter="-", train_method="full")
    previous = [(layer, vars(layer).get("forward")) for _, layer in targets]
    with ExitStack() as stack:
        stack.callback(restore)
        network, record = ParticleNetwork.load(lm, path)
        def remove():
            for layer, old, owned in captured:
                if layer.forward is not owned:
                    raise RuntimeError("Music3 projection ownership changed during playback")
                if old is None:
                    vars(layer).pop("forward", None)
                else:
                    layer.forward = old
        captured = [(layer, old, layer.forward) for layer, old in previous]
        stack.callback(remove)
        yield network, record


@contextmanager
def attach(lm, artifact, *, model_identity=None):
    """Bind a merged native-safetensors slider to an existing Music3 LM for semantic generation."""
    from particle_slider_merging.union import open_union
    with ExitStack() as stack:
        leaves = stack.enter_context(open_union(artifact, model=MODEL))
        if is_cycle28(leaves[0][0]):
            from types import SimpleNamespace
            from particle_sliders.joint2_audio import studio_rack
            from .joint2 import verify_assets
            verify_assets(model_identity["model_dir"])
            scale = stack.enter_context(studio_rack(calibrated(leaves), lambda path: open_paired(path, lm)))
            yield SimpleNamespace(scaled=scale)
            return
        slider, first_meta = stack.enter_context(released_network(lm, leaves[0][0]))
        if model_identity is not None and first_meta.get("model_identity") not in (None, model_identity):
            raise ValueError("Music3 host identity differs from source adapter")
        expected = slider.state_dict()
        states = []
        for path, _ in leaves[1:]:
            state, cohort = _native_file(path)
            if (cohort["model_identity"] != first_meta.get("model_identity") or state.keys() != expected.keys()
                    or any(v.shape != expected[k].shape for k, v in state.items())):
                raise ValueError("Native Music3 merge source differs from attached host")
            states.append(state)
        stack.callback(_install(slider, states, [weight for _, weight in leaves]))
        yield slider


@contextmanager
def _open_native(artifact, options, operation, request):
    if (operation != "response" or request.get("references") or request.get("output_type")
            or set(options) - {"device", "model_dir", "dummy", "seed"}):
        raise ValueError("Music3 native merge inference accepts an unpadded token response")
    options = dict(options)
    seed = options.pop("seed", 7)
    if options.get("dummy"):
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
            host = Music3Backend(**options)
    else:
        host = Music3Backend(**options)
    with attach(host.model, artifact, model_identity=host.identity) as slider:
        class Responses:
            @torch.no_grad()
            def response(self, *, ids, strength=1., seed=0):
                if not ids or not all(type(x) is int and x >= 0 for x in ids):
                    raise ValueError("Expected unpadded Music3 token IDs")
                if isinstance(strength, bool) or not 0 <= strength <= 1:
                    raise ValueError("Music3 response strength must be in [0, 1]")
                tokens = torch.tensor([ids], device=host.device, dtype=torch.long)
                limit = host.model.embed.num_embeddings if host.dummy else host.model.config.vocab_size
                if max(ids) >= limit:
                    raise ValueError("Music3 token exceeds native vocabulary")
                with slider.scaled(strength):
                    return host.hidden(tokens, torch.ones_like(tokens))
        yield Responses()


def open_merged(artifact, *, options=None, operation="response", **request):
    from particle_slider_merging.native import open_raw_union
    from particle_slider_merging.union import read_manifest
    from particle_sliders import anima_v2_audio, joint2_audio
    cohort = read_manifest(artifact, model=MODEL)["cohort"]
    if cohort.get("format") in (FORMAT, joint2_audio.FORMAT, anima_v2_audio.FORMAT):
        return _open_native(Path(artifact), options or {}, operation, request)
    return open_raw_union(artifact, model=MODEL, backend_names=BACKENDS,
                          install=_install_raw, options=options, operation=operation, **request)


merge.open_inference = open_merged
