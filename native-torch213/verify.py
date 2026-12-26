"""Verify a staged Music3 snapshot against the installed candidate, on CPU."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path


CANDIDATE_VERSION = "0.3.1+torch213cu126"


def cpu_response(torch, config, root, index, tokenizer):
    """Stream one approved decoder layer at a time for a bounded CPU parity check."""
    from safetensors import safe_open
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding

    def tensor(name):
        with safe_open(root / index[name], framework="pt", device="cpu") as archive:
            return archive.get_tensor(name)

    def digest(hidden):
        return hashlib.sha256(hidden.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

    config._attn_implementation = "eager"
    ids = tokenizer("piano<|audio_start|>", add_special_tokens=False).input_ids
    if ids != [79, 13088, 151669]:
        raise ValueError("fixed Music3 probe token IDs changed")
    with torch.inference_mode():
        embedding = "model.embed_tokens.weight"
        with safe_open(root / index[embedding], framework="pt", device="cpu") as archive:
            rows = archive.get_slice(embedding)
            hidden = torch.cat([rows[i:i + 1, :] for i in ids]).unsqueeze(0)
        positions = torch.arange(len(ids)).unsqueeze(0)
        rope = Qwen3RotaryEmbedding(config=config)(hidden, positions)
        mask = torch.full((len(ids), len(ids)), torch.finfo(hidden.dtype).min, dtype=hidden.dtype)
        mask = torch.triu(mask, diagonal=1)[None, None, :, :]
        layers = []
        for number in range(config.num_hidden_layers):
            prefix = f"model.layers.{number}."
            with torch.device("meta"):
                layer = Qwen3DecoderLayer(config=config, layer_idx=number)
            layer.load_state_dict({name.removeprefix(prefix): tensor(name) for name in index
                                   if name.startswith(prefix)}, strict=True, assign=True)
            hidden = layer.eval()(hidden, attention_mask=mask, position_ids=positions, position_embeddings=rope)
            layers.append(digest(hidden))
            del layer
        with torch.device("meta"):
            norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        norm.load_state_dict({"weight": tensor("model.norm.weight")}, strict=True, assign=True)
        response = norm(hidden)
        if not response.isfinite().all() or torch.cuda.is_initialized():
            raise RuntimeError("invalid CPU Music3 response")
        return {"token_ids": ids, "shape": list(response.shape), "decoder_sha256": layers,
                "final_bf16_sha256": digest(response)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="staged snapshot with qualification-manifest.json")
    parser.add_argument("--cpu-response", action="store_true",
                        help="also run the fixed BF16 decoder comparison using one CPU thread")
    parser.add_argument("--reference", action="store_true",
                        help="require the original 0.3.0 wheel for the CPU response comparison")
    args = parser.parse_args()
    if args.reference and not args.cpu_response:
        parser.error("--reference requires --cpu-response")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        parser.error("set CUDA_VISIBLE_DEVICES='' for this CPU qualification process")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        parser.error("set CUBLAS_WORKSPACE_CONFIG=:4096:8")
    required = "0.3.0" if args.reference else CANDIDATE_VERSION
    if version("music3-particle-sliders") != required:
        parser.error(f"install music3-particle-sliders {required} in an isolated environment")

    if not args.reference:
        from music3.response_source import verify_response_core

        verify_response_core()

    import torch
    from music3 import native_assets

    torch.set_num_threads(1)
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

    root = args.model_dir.resolve()
    lock = json.loads(native_assets.LOCK.read_text())
    options = dict(model_dir=str(root), manifest=str(root / "qualification-manifest.json"),
                   manifest_sha256=lock["staged_manifest_sha256"], device="cuda:0",
                   native_numerical_profile=native_assets.PROFILE, pg_source_profile=native_assets.PG_PROFILE,
                   penalty_input_domain="continuous", base_precision="bfloat16")
    preflight = native_assets.verify_native(options)

    from safetensors import safe_open
    from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", local_files_only=True, trust_remote_code=False)
    if tokenizer.convert_tokens_to_ids("<|audio_start|>") != 151669:
        raise ValueError("installed tokenizer differs from the approved Music3 vocabulary")
    config = Qwen3Config.from_pretrained(root / "language_model", local_files_only=True)
    # The meta device builds the complete production class and shapes without allocating model weights.
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config)
    required = {key: tuple(tensor.shape) for key, tensor in model.state_dict().items()}
    index = json.loads((root / "language_model/model.safetensors.index.json").read_text())["weight_map"]
    if set(required) != set(index):
        raise ValueError("Qwen3 state and the approved Music3 index have different keys")
    for shard in sorted(set(index.values())):
        with safe_open(root / "language_model" / shard, framework="pt", device="cpu") as archive:
            if set(archive.keys()) != {key for key, filename in index.items() if filename == shard}:
                raise ValueError(f"checkpoint tensor inventory differs in {shard}")
            for key in archive.keys():
                tensor = archive.get_slice(key)
                if tuple(tensor.get_shape()) != required[key] or tensor.get_dtype() != "BF16":
                    raise ValueError(f"checkpoint tensor schema differs for {key}")
    elements = sum(tensor.numel() for tensor in model.state_dict().values())
    if (len(required), elements) != (lock["tensor_count"], lock["elements"]):
        raise ValueError("checkpoint size differs from the reviewed model identity")
    if native_assets.verify_native(options) != preflight or torch.cuda.is_initialized():
        raise RuntimeError("source admission changed during CPU verification")
    result = dict(profile=native_assets.PROFILE, torch=preflight["actual_torch"],
                          cuda_build=preflight["cuda_build"], revision=preflight["model_revision"],
                          matched_runtime_files=preflight["runtime_source_files"], model_files=len(lock["files"]),
                          verified_file_bytes=sum(f["bytes"] for f in lock["files"].values()),
                          checkpoint_tensors=len(required), elements=elements, cuda_initialized=False)
    if args.cpu_response:
        result["cpu_response"] = cpu_response(torch, config, root / "language_model", index, tokenizer)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
