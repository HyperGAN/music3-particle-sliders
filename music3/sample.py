"""Studio/fleet MP3 worker using the original MiniMax semantic and acoustic stages."""
from contextlib import ExitStack, contextmanager, redirect_stdout
import gc
import json
import math
import os
from pathlib import Path
from shutil import which
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

import torch

from .merge import MODEL, _install_raw_network, attach, calibrated, is_cycle28, open_paired, released_network


def _load_components(pipe, root, *, language_model=None):
    # Local modular configs can still contain Hub IDs. Bind every component
    # explicitly to the chosen model directory, retaining its original subfolder.
    names = [name for name, spec in pipe._component_specs.items()
             if spec.default_creation_method == "from_pretrained"]
    if language_model is not None:
        names.remove("language_model")
        pipe.update_components(language_model=language_model)
    pipe.load_components(names=names, dtype=torch.bfloat16,
                         pretrained_model_name_or_path={name: str(root) for name in names},
                         subfolder={name: name for name in names}, local_files_only=True,
                         attn_implementation={"language_model": "eager"})
    if any(getattr(pipe, name, None) is None for name in pipe._component_specs):
        raise ValueError("Incomplete local Music3 pipeline")


@contextmanager
def _raw_model(leaves, options):
    """Admit the product's original native RAW model before binding its acoustic stages."""
    from particle_sliders.engine import _validate_module
    from particle_sliders.inference import InferenceSpec, native_identity
    from particle_slider_merging.native import _raw_packet
    from particle_sliders.inference import read_inference, open_inference
    backend = read_inference(leaves[0][0])["specification"]["backend"]
    if backend in ("music3-joint2", "music3-anima-v2"):
        if backend == "music3-joint2":
            from .joint2 import INFERENCE
        else:
            from .anima_v2 import INFERENCE
        if len(leaves) != 1 or leaves[0][1] != 1:
            raise ValueError("Merged Music3 v2 RAW archives require a fitted safetensors export")
        with open_inference(leaves[0][0], options=options, backend=INFERENCE, operation="response") as session:
            native = session.binding.audio_native
            yield native.model, native.network
        return
    from . import lifecycle

    packets = [_raw_packet(path, ("music3",)) for path, _ in leaves]
    descriptor = packets[0]["specification"]
    if any(packet["specification"] != descriptor for packet in packets[1:]):
        raise ValueError("Music3 RAW cohorts differ")
    spec = InferenceSpec(descriptor)
    factory = lifecycle.INFERENCE
    if factory._sources() != descriptor["factory_sources"]:
        raise ValueError("Install the original Music3 inference factory for this RAW")
    factory.validate(options, spec)
    native = lifecycle._inference_options(options, spec)
    if native.get("dummy"):
        raise ValueError("A Music3 waveform requires its pretrained language model")
    with ExitStack() as stack:
        with lifecycle.native_initialization_rng(native):
            adapter, _, close = lifecycle._build_native(native)
        stack.callback(close)
        identity = native_identity(adapter, model_identity=adapter.model_identity,
                                   protocol="music3-native-final-ar-hidden-v2-engine")
        if identity != spec.identity:
            raise ValueError("Music3 frozen model, architecture or source differs from the RAW")
        for packet in packets:
            _validate_module(adapter.network, packet["network"])
        adapter.network.load_state_dict(packets[0]["network"], strict=True)
        if len(packets) > 1:
            stack.callback(_install_raw_network(adapter.network, packets, [weight for _, weight in leaves]))
        yield adapter.model, adapter.network


@contextmanager
def _single_native(lm, path, identity):
    with released_network(lm, path) as (slider, metadata):
        if metadata.get("model_identity") not in (None, identity):
            raise ValueError("Music3 adapter and model identities differ")
        yield slider


def _stage(root, device, block, *, lm=None):
    from diffusers import MiniMaxMusic3ModularPipeline
    pipe = MiniMaxMusic3ModularPipeline(blocks=block(), pretrained_model_name_or_path=str(root),
                                       local_files_only=True)
    _load_components(pipe, root, language_model=lm)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(device)


def _semantic(root, device, artifact, options, scene, alpha, seconds):
    from diffusers.modular_pipelines.minimax_music3.modular_blocks_minimax_music3 import MiniMaxMusic3SemanticGenerationStep
    from particle_slider_merging.union import open_rack, is_union

    with ExitStack() as stack:
        leaves = stack.enter_context(open_rack([(artifact, 1.)], model=MODEL)) if artifact else []
        if leaves and zipfile.is_zipfile(leaves[0][0]):
            lm, network = stack.enter_context(_raw_model(leaves, options))
        else:
            lm, network = None, None
        pipe = _stage(root, device, MiniMaxMusic3SemanticGenerationStep, lm=lm)
        if leaves and network is None:
            host = pipe.language_model
            identity = dict(model_dir=str(root), hidden_size=host.config.hidden_size,
                            num_layers=host.config.num_hidden_layers)
            if is_cycle28(leaves[0][0]):
                from .joint2 import verify_assets
                verify_assets(root)
                from particle_sliders.joint2_audio import studio_rack
                scale = stack.enter_context(studio_rack(calibrated(leaves), lambda path: open_paired(path, host)))
                stack.enter_context(scale(alpha))
            elif is_union(artifact):
                network = stack.enter_context(attach(host, artifact, model_identity=identity))
            else:
                network = stack.enter_context(_single_native(host, artifact, identity))
        if network is not None:
            stack.enter_context(network.scaled(alpha))
        return pipe(prompt=scene["prompt"], lyrics=scene.get("lyrics") or "",
                    audio_duration=seconds, generator=torch.Generator(device).manual_seed(scene["seed"]),
                    output_type="pt")


def _encoder():
    return which("ffmpeg") or str(Path(sys.executable).with_name("ffmpeg"))


def check(request):
    """Probe every staged component and the MP3 encoder without opening the model on GPU."""
    from diffusers import MiniMaxMusic3ModularPipeline
    from diffusers.modular_pipelines.minimax_music3.decoders import MiniMaxMusic3VocoderDecodeStep
    from diffusers.modular_pipelines.minimax_music3.modular_blocks_minimax_music3 import (
        MiniMaxMusic3CoreDenoiseStep, MiniMaxMusic3SemanticGenerationStep,
    )
    from safetensors import safe_open
    if request["model"] != MODEL or MiniMaxMusic3ModularPipeline is None:
        raise ValueError("Expected a MiniMax Music3 runtime")
    opts = request["options"]
    root = Path(opts["model_dir"]).resolve(strict=True)
    device = torch.device(opts.get("device", "cuda:0"))
    if device.type == "cuda" and (device.index or 0) >= torch.cuda.device_count():
        raise ValueError("Configured Music3 GPU is unavailable")
    for name in ("modular_model_index.json", "tokenizer/tokenizer_config.json", "tokenizer/tokenizer.json",
                 "scheduler/scheduler_config.json"):
        if not (root / name).is_file():
            raise ValueError("Missing local Music3 component: " + name)
    for name in ("language_model", "condition_encoder", "rvq_depth_decoder", "transformer", "vocoder"):
        directory = root / name
        json.loads((directory / "config.json").read_text())
        indices = list(directory.glob("*.safetensors.index.json"))
        if indices:
            shards = {directory / filename for index in indices
                      for filename in json.loads(index.read_text())["weight_map"].values()}
        else:
            shards = set(directory.glob("*.safetensors"))
        if not shards:
            raise ValueError("Missing local Music3 weights: " + name)
        for path in shards:
            with safe_open(path, framework="pt", device="cpu") as handle:
                if not handle.keys():
                    raise ValueError("Empty local Music3 weights: " + name)
    # Earlier Diffusers builds expose the pipeline name but lack the generation
    # and denoising stages. Check the same local block graph used by render().
    for block in (MiniMaxMusic3SemanticGenerationStep, MiniMaxMusic3CoreDenoiseStep,
                  MiniMaxMusic3VocoderDecodeStep):
        MiniMaxMusic3ModularPipeline(blocks=block(), pretrained_model_name_or_path=str(root),
                                    local_files_only=True)
    encoders = subprocess.check_output([_encoder(), "-hide_banner", "-encoders"], text=True)
    return {"ready": "libmp3lame" in encoders}


def render(request):
    from diffusers.modular_pipelines.minimax_music3.modular_blocks_minimax_music3 import MiniMaxMusic3CoreDenoiseStep
    from diffusers.modular_pipelines.minimax_music3.decoders import MiniMaxMusic3VocoderDecodeStep

    if request["model"] != MODEL or request["scene"].get("modality", "audio") != "audio":
        raise ValueError("Expected a MiniMax Music3 audio request")
    scene, options = request["scene"], request["options"]
    if set(options) - {"model_dir", "device", "manifest", "manifest_sha256"}:
        raise ValueError("Unknown Music3 runtime option")
    root = Path(options["model_dir"]).resolve(strict=True)
    device = torch.device(options.get("device", "cuda:0"))
    output = Path(request["output"])
    if not output.is_absolute() or output.suffix.lower() != ".mp3" or output.exists():
        raise ValueError("Expected a new absolute .mp3 output path")
    alpha, seconds = float(request["strength"]), float(scene.get("duration_sec") or 30.)
    if not math.isfinite(alpha) or not 0 < seconds <= 360:
        raise ValueError("Expected finite strength and a duration within the Music3 six-minute window")
    if scene.get("negative_prompt"):
        raise ValueError("Music3 uses a caption and lyrics in its native conditioning")
    artifact = request.get("adapter")
    # Release each model before loading the next. Keep the original generator, CFG
    # state and frame hiddens in a single PipelineState through all three stages.
    with torch.no_grad():
        state = _semantic(root, device, artifact, options, scene, alpha, seconds)
        for block in (MiniMaxMusic3CoreDenoiseStep, MiniMaxMusic3VocoderDecodeStep):
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            pipe = _stage(root, device, block)
            state = pipe(state=state)
            rate = int(pipe.sampling_rate)
            del pipe
        waveform = torch.as_tensor(state.get("audios")[0], device="cpu").float()
        if waveform.ndim != 2 or waveform.shape[0] not in (1, 2) or not waveform.shape[1] or not waveform.isfinite().all():
            raise ValueError("Music3 returned an invalid waveform")
    # The worker publishes exactly one playable file after successful encoding.
    with TemporaryDirectory(dir=output.parent) as tmp:
        encoded = Path(tmp) / "audio.mp3"
        subprocess.run([_encoder(), "-hide_banner", "-loglevel", "error", "-f", "f32le",
                        "-ar", str(rate), "-ac", str(waveform.shape[0]), "-i", "pipe:0",
                        "-codec:a", "libmp3lame", "-q:a", "2", str(encoded)],
                       input=waveform.T.contiguous().numpy().tobytes(), check=True)
        os.link(encoded, output)
    return {"output": str(output), "nsfw_level": "safe"}


def _configure_raw_worker(artifact, *, strict=False):
    """Select the original RAW numerical profile inside this single-job process."""
    from particle_slider_merging.union import is_union, read_manifest
    if not strict:
        if not artifact:
            return
        raw = zipfile.is_zipfile(artifact)
        if not raw and is_union(artifact):
            raw = read_manifest(artifact, model=MODEL)["cohort"].get("backend") == "music3"
        if not raw:
            return
    if torch.cuda.is_initialized():
        raise RuntimeError("Set the Music3 RAW profile before initializing CUDA")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)


def main():
    request = json.load(sys.stdin)
    # Native component loaders can log to fd 1 even when Python stdout is redirected.
    sys.stdout.flush()
    fd = os.dup(1)
    try:
        os.dup2(2, 1)
        with redirect_stdout(sys.stderr):
            if sys.argv[1:] == ["--check"]:
                result = check(request)
            elif not sys.argv[1:]:
                _configure_raw_worker(request.get("adapter"), strict=request.get("strict_music_vibe") is True)
                result = render(request)
            else:
                raise ValueError("Usage: music3-sample [--check]")
    finally:
        os.dup2(fd, 1)
        os.close(fd)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
