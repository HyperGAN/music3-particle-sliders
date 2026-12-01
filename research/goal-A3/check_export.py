"""Verify the research export on a real scoped packet from the installed CPU fixture test."""
import argparse
import json
import runpy
from pathlib import Path

from music3_scoped import file_pin
from music3_scoped.util import read_packet
from particle_slider_merging.native import _raw_packet
from export_scoped import export


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    harness = runpy.run_path(str(args.runtime/"scoped/tests/test_music3_explicit_cached_scoped.py"))
    pin = file_pin(args.raw)
    packet = read_packet(pin)
    config = packet["options"]["config"]
    if config["lane"] != "cpu-fixture" or packet["completed_steps"] != 1:
        raise ValueError("Use the single-update synthetic fixture from the exact product test")
    def admit(request):
        return (request["operation"] == "inference" and request["cohort_id"] == packet["cohort_id"]
                and request["options"] == packet["options"] and request["completed_cache_metadata_only"] == packet["cache_identity"]
                and request["new_teacher_or_tokenizer_calls"] == 0 and request["fresh_PG_initialization_calls"] == 0)
    try:
        _raw_packet(args.raw, ("music3",))
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"direct RAW-v2 reader: {type(exc).__name__}: {exc}", flush=True)
    else:
        raise AssertionError("Public reader accepted scoped RAW directly; reassess need for conversion")
    print(json.dumps(export(pin, args.out, component_factory=harness["factory"], owner_admission=admit, ids=[11,17,19]),
                     sort_keys=True))


if __name__ == "__main__":
    main()
