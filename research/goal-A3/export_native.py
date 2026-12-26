"""Open an authenticated A3 native RAW on its frozen host and test the released-loader export."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from music3_scoped import file_pin
from music3_scoped.util import read_packet
from native_preflight import configure
from export_scoped import export
from run_arm import record, verify_origins


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--raw-sha256", required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    pin = file_pin(args.raw)
    if pin.sha256 != args.raw_sha256:
        raise ValueError("A3 RAW changed")
    packet = read_packet(pin)
    completed = json.loads((args.cache/"completed.json").read_text())
    config = packet["options"]["config"]
    if config["lane"] != "native4096" or packet["completed_steps"] != 32 or config["ema_decay"] is not None:
        raise ValueError("Expected native A3 RAW32")
    if packet["cache_identity"]["teacher_identity"]["model_identity"] != completed["config"]["model_identity"]:
        raise ValueError("Frozen model identity differs")
    if (packet["cache_identity"]["whole_file"] != completed["cache"] or
            completed["cache"] != record(completed["cache"]["path"])):
        raise ValueError("Completed native cache changed")
    cache = read_packet(file_pin(completed["cache"]["path"]))
    if cache["teacher_origins"] != completed["origins"]:
        raise ValueError("Completed native teacher origins differ")
    verify_origins(completed["origins"])
    ids = list(cache["rows"][0]["row"]["neutral_ids"])
    def admit(request):
        return (request["operation"] == "inference" and request["options"] == packet["options"]
                and request["completed_cache_metadata_only"] == packet["cache_identity"]
                and request["cohort_id"] == packet["cohort_id"] and request["new_teacher_or_tokenizer_calls"] == 0
                and request["fresh_PG_initialization_calls"] == 0)
    def factory(request):
        if not admit(request):
            raise ValueError("Unexpected native request")
        return AutoModelForCausalLM.from_pretrained(str(Path(config["model_dir"])/"language_model"),
                   local_files_only=True, trust_remote_code=False, use_safetensors=True,
                   torch_dtype=torch.bfloat16, attn_implementation="eager").to(config["device"]).eval().requires_grad_(False)
    configure()
    torch.cuda.set_per_process_memory_fraction((22*2**30)/torch.cuda.get_device_properties(0).total_memory, 0)
    print(json.dumps(export(pin, args.out, component_factory=factory, owner_admission=admit, ids=ids), sort_keys=True))


if __name__ == "__main__":
    main()
