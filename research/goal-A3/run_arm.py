"""Collect genuine Music3 response teachers or train a fresh scoped RAW32 on the frozen cache.

Run on one leased, resource-guarded CUDA GPU with the exact Music3 runtime installed.
Use a new output for each collection or training attempt. Preserve failed outputs.
"""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from music3 import lifecycle
from music3.native_assets import PROFILE
from music3.native_binding import assemble_text, assert_audio_start, tokenize_text
from music3_scoped import file_pin, open_training, save_prepared_cache
from music3_scoped import api, cache, ownership
from particle_sliders.audio import AudioRow

from native_preflight import configure


def record(path):
    pin = file_pin(path)
    return dict(path=pin.path, bytes=pin.bytes, sha256=pin.sha256)


def verify_origins(origins):
    for origin in origins:
        for rec in origin["source_files"] + origin["whole_output_files"]:
            if record(rec["path"]) != rec:
                raise ValueError("Teacher material or generator source changed")
    return True


def collect(args, config, rows):
    collector = args.out/"collector.py"
    teachers = args.out/"teachers.json"
    shutil.copyfile(__file__, collector)
    shutil.copyfile(PANELS, teachers)
    if rows != json.loads(teachers.read_bytes())[args.concept]:
        raise ValueError("Frozen training rows changed")
    options = dict(api.original_options(config), rows=rows)
    lifecycle.validate(options)
    with lifecycle.native_initialization_rng(options):
        adapter, tokenizer, close = lifecycle._build_native(options, checkpointing=True)
    try:
        config["model_identity"] = adapter.model_identity
        (args.out/"verified-config.json").write_text(json.dumps(config, sort_keys=True))
        fields = []
        whole = []
        with lifecycle.observe_native(adapter.model, adapter.network, options), torch.no_grad():
            for i, row in enumerate(rows):
                ids = []
                for caption in ("neutral", "positive"):
                    tokens, mask = tokenize_text(tokenizer, assemble_text(row[caption], row["lyrics"]), adapter.model.device)
                    assert_audio_start(tokens, mask, tokenizer, where="A3 frozen teacher collector")
                    prefix = tuple(tokens[0][mask[0].bool()].tolist()) + tuple(row["history_ids"])
                    if len(prefix) > config["max_sequence_length"]:
                        raise ValueError("Teacher context exceeds native budget")
                    ids.append(prefix)
                original = adapter.prepare(AudioRow(*ids, history_tokens=len(row["history_ids"])))
                field = cache.restore(cache.dump(original), "cpu")
                path = args.out/f"teacher-{i}.pt"
                torch.save(cache.dump(field), path)
                fields.append(field)
                whole.append(path)
    finally:
        close()
    seal(config, args, fields, whole, collector, teachers)


def seal(config, args, fields, whole, collector, teachers):
    from music3 import native_binding
    from music3_scoped.util import read_packet
    # The released model identity includes TorchVersion, a str subclass that the
    # scoped weights-only reader cannot deserialize. Preserve its exact text.
    assets = config["model_identity"]["native_assets"]
    if assets["actual_torch"] != torch.__version__:
        raise ValueError("Verified Torch version differs from the current runtime")
    assets["actual_torch"] = str(assets["actual_torch"])
    sources = [record(p) for p in (collector, teachers, lifecycle.__file__, native_binding.__file__, config["manifest"])]
    origins = [dict(scope="completed-native", complete_prepared_output=True, row=i,
                    teacher_identity=cache.teacher_identity(config), whole_output_files=[record(path)],
                    source_files=sources) for i, path in enumerate(whole)]
    def admit(request):
        return (request["operation"] == "serialize-completed-cache" and request["teacher_origins"] == origins
                and request["teacher_identity"] == cache.teacher_identity(config) and verify_origins(origins))
    pin = save_prepared_cache(args.out/"cache.pt", config=config, prepared=fields, teacher_origins=origins,
                              cache_id="A3-"+args.concept, scope="completed-native", owner_admission=admit)
    packet = read_packet(pin)
    if packet["teacher_identity"] != cache.teacher_identity(config):
        raise ValueError("Restricted reader returned a different teacher identity")
    receipt = dict(config=config, cache=record(pin.path), origins=origins, concept=args.concept)
    (args.out/"completed.json").write_text(json.dumps(receipt, sort_keys=True))



def load_base(config):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(str(Path(config["model_dir"])/"language_model"),
               local_files_only=True, trust_remote_code=False, use_safetensors=True,
               torch_dtype=torch.bfloat16, attn_implementation="eager").to(config["device"]).eval().requires_grad_(False)


def train(args, verified_model=None):
    if args.cache is None:
        raise ValueError("Training requires the completed cache directory")
    completed = json.loads((args.cache/"completed.json").read_text())
    config, pin = completed["config"], completed["cache"]
    if completed["concept"] != args.concept or record(pin["path"]) != pin:
        raise ValueError("Wrong cache for this concept")
    if (Path(config["model_dir"]) != args.model_dir.resolve(strict=True) or
            config["manifest_sha256"] != args.manifest_sha256):
        raise ValueError("Caller model or manifest differs from completed cache")
    config["seed"] = args.seed
    verify_origins(completed["origins"])
    cohort = f"A3-{args.concept}-baseline-s{args.seed}"
    mode = "resume" if args.resume else "fresh"
    def admit(request):
        return (request["operation"] == mode and request["cohort_id"] == cohort
                and request["options"]["config"] == config and request["new_teacher_or_tokenizer_calls"] == 0
                and verify_origins(completed["origins"]))
    def factory(request):
        if not admit(request):
            raise ValueError("Unrecognized native training request")
        return verified_model if verified_model is not None else load_base(config)
    with open_training(config=config, cache=file_pin(pin["path"]), directory=args.out/"training",
                       mode=mode, resume=file_pin(args.resume) if args.resume else None, cohort_id=cohort, component_factory=factory, owner_admission=admit, ema_decay=None) as owner:
        for i in range(owner.inherited_steps + 1, 33):
            owner.update()
            if i % 8 == 0:
                owner.save(args.out/f"FULL{i}.pt")
                owner.export(args.out/f"RAW{i}.pt")
                print(f"{100*i//32}%  completed_updates={owner.game.completed_steps}", flush=True)
        if owner.game.completed_steps != 32:
            raise ValueError("Expected the registered RAW32 endpoint")
        final = args.out/"RAW32.pt" if owner.inherited_steps < 32 else Path(owner.entry_RAW.path)
        receipt = dict(arm=cohort, concept=args.concept, seed=args.seed, completed_steps=32, horizon=128, ema_decay=None,
                       core_commit=lifecycle.MILESTONE, particlegan="0.11.1", cache=pin, raw=record(final))
        (args.out/"training.json").write_text(json.dumps(receipt, indent=2))


PANELS = Path(__file__).with_name("panels")/"teachers.json"


def native_config(args):
    root = args.model_dir.resolve(strict=True)
    return dict(lane="native4096", model_identity={}, steps=128, batch=2, seed=args.seed, width=4096,
                  device="cuda:0", base_precision="bfloat16", checkpointing=True, max_sequence_length=256,
                  pg_source_profile="release-0.11.1", penalty_input_domain="continuous", preset="bispf_optimized",
                  ema_decay=None, lr=1e-6, d_lr_mult=18000.000000000004, prior_lr_mult=29999.999999999996,
                  model_dir=str(root), manifest=str(root/"qualification-manifest.json"),
                  manifest_sha256=args.manifest_sha256, native_numerical_profile=PROFILE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["collect","train","recover-train","reseal-train"], required=True)
    p.add_argument("--concept", choices=["piano","brightness"], required=True)
    p.add_argument("--seed", type=int, required=True, choices=[1,2,3])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cache", type=Path)
    p.add_argument("--partial", type=Path, help="Source directory of the two pinned A3 teacher rows")
    p.add_argument("--resume", type=Path, help="Exact FULL from the same A3 arm and seed")
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--manifest-sha256", required=True)
    args = p.parse_args()
    if len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        p.error("Expose exactly one leased GPU")
    if args.resume and args.stage != "train":
        p.error("Only training can resume a FULL")
    configure()
    ownership.guard()
    torch.cuda.set_per_process_memory_fraction((22*2**30) / torch.cuda.get_device_properties(0).total_memory, 0)
    args.out = args.out.absolute()
    args.out.mkdir(exist_ok=False, parents=True)
    if args.stage == "train":
        train(args)
        return
    config = native_config(args)
    if args.stage == "reseal-train":
        from recover_piano import verify_saved_rows, verified_config
        fields, paths = verify_saved_rows(args)
        config = verified_config(args)
        seal(config, args, fields, paths, args.partial/"collector.py", args.partial/"teachers.json")
        args.cache = args.out
        train(args)
        return
    if args.stage == "recover-train":
        from recover_piano import verify_saved_rows
        fields, paths = verify_saved_rows(args)
        # The original collector authenticated all native bytes before writing either row.
        # Reconcile that exact base identity on the resident model before sealing the cache.
        lifecycle._validate_model(api.original_options(config))
        model = load_base(config)
        config["model_identity"] = api.model_identity(model, config)
        (args.out/"verified-config.json").write_text(json.dumps(config, sort_keys=True))
        seal(config, args, fields, paths, args.partial/"collector.py", args.partial/"teachers.json")
        args.cache = args.out
        train(args, model)
        return
    collect(args, config, json.loads(PANELS.read_text())[args.concept])


if __name__ == "__main__":
    main()
