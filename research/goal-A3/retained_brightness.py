"""Measure the frozen whole-mix descriptor on selected historical Crisp Piano pairs."""
import argparse
import json
from pathlib import Path
from statistics import mean

from brightness import brightness
from parse_run import checked


def measure(product, archive):
    release = json.loads((product/"docs/finished-output-lr-decision.json").read_text())
    result = json.loads(checked(release["evidence"]["result"], archive/"result.json").read_bytes())
    samples = {m["id"]:m for m in result["measurements"]}
    rows = []
    for pair in result["matched_pairs"]:
        if pair["arm_id"] != release["best_tested_control_id"]:
            continue
        off, on = (samples[pair[k]]["file"] for k in ("OFF_id","ON_id"))
        low, high = brightness(checked(off)), brightness(checked(on))
        rows.append(dict(case=pair["case_id"], off=low, on=high, delta=high-low,
                         off_sha256=off["sha256"], on_sha256=on["sha256"]))
    if len(rows) != 4 or {r["case"] for r in rows} != set(release["per_case_gains"]):
        raise ValueError("Original four-case panel required")
    return dict(concept_trained="Crisp Piano", scored="whole-mix treble-power fraction",
                panel="historical development", cases=rows, mean_delta=mean(r["delta"] for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("product", type=Path)
    p.add_argument("archive", type=Path)
    args = p.parse_args()
    print(json.dumps(measure(args.product, args.archive), sort_keys=True, indent=2))
