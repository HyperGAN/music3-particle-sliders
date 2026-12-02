"""Read the product pin and verify the original selected RAW, sources and native WAV bank."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path


def read(path):
    return Path(path).read_bytes()


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(record, path=None):
    path = Path(path or record["path"])
    if path.stat().st_size != record["bytes"] or digest(path) != record["sha256"]:
        raise ValueError(f"Archived content differs: {path.name}")
    return path


def pins(prod):
    lock = json.loads(read(Path(prod)/"music3/response-core.lock.json"))
    return dict(core_commit=lock["core"]["commit"], particlegan=lock["particlegan"]["version"])


def parse(prod, out=None, split="development"):
    """Parse one complete A3 seed; incomplete panels cannot become measured scores."""
    result = pins(prod)
    if out is None:
        return result
    out = Path(out)
    training = json.loads(read(out/"training.json"))
    if any(training[k] != result[k] for k in result) or training["ema_decay"] is not None:
        raise ValueError("Training runtime or EMA differs from the product")
    if training["completed_steps"] != 32 or training["horizon"] != 128 or training["seed"] not in (1,2,3):
        raise ValueError("Unexpected training seed or endpoint")
    checked(training["cache"])
    checked(training["raw"])
    panel = json.loads(read(Path(__file__).with_name("panels")/"cases.json"))
    expected = [c for c in panel if c["split"] == split and c["concept"] == training["concept"]]
    if len(expected) != 8:
        raise ValueError("Unknown registered panel")
    rows = []
    clip_hashes = {}
    for case in expected:
        folder = out/"scores"/split/case["id"]
        r = json.loads(read(folder/"case-result.json"))
        if r["case"] != case or r["raw_sha256"] != training["raw"]["sha256"]:
            raise ValueError("Scored case or RAW differs from training")
        if digest(folder/"lm_scores.json") != r["lm_file_sha256"] or json.loads(read(folder/"lm_scores.json"))["verdict"] != r["lm_score"]:
            raise ValueError("Frozen LM verdict changed")
        actual_wavs = sorted(digest(w) for w in folder.glob("*.wav"))
        if actual_wavs != sorted(r["clip_sha256"].values()):
            raise ValueError("Ladder audio differs from first scores")
        if r["proxy_delta"] != r["on"]-r["off"]:
            raise ValueError("Wrong matched gain")
        rows.append(r)
        clip_hashes[case["id"]] = r["clip_sha256"]
    settings = {(r["schedule"],r["on_strength"]) for r in rows}
    if len(settings) != 1:
        raise ValueError("A seed receipt must bind one frozen setting across captions")
    schedule, strength = settings.pop()
    mean = lambda key: statistics.mean(r[key] for r in rows)
    return dict(**result, teacher_cache_sha256=training["cache"]["sha256"], raw_sha256=training["raw"]["sha256"],
                training_seeds=[training["seed"]], strength_schedule=dict(kind=schedule,strength=strength),
                clip_sha256=clip_hashes, metrics={r["case"]["id"]:r for r in rows},
                score=dict(name=training["concept"]+" ON minus OFF", per_seed=[mean("proxy_delta")],
                           off=[mean("off")], on=[mean("on")]),
                every_lm_pass=all(r["lm_score"]=="PASS" for r in rows))


def retained(prod, out):
    prod = Path(prod)
    current = pins(prod)
    published = json.loads(read(prod / "docs/finished-output-lr-decision.json"))
    evidence = published["evidence"]
    decision_file = checked(evidence["decision"], Path(out) / evidence["decision"]["artifact_id"])
    decision = json.loads(read(decision_file))
    result_file = checked(evidence["result"], Path(out) / evidence["result"]["artifact_id"])
    data = json.loads(read(result_file))
    checked(decision["Root_terminal"])
    raw = checked(decision["RAW"])
    checked(evidence["RAW"], raw)
    session = json.loads(read(checked(decision["original_session"])))
    native = json.loads(read(raw.with_name("result.json")))
    source = json.loads(read(raw.with_name("source-runtime.json")))
    manifest = json.loads(read(checked(decision["bank_manifest"])))
    protocol = json.loads(read(checked(manifest["effect_protocol"])))
    if native["raw_v2_sha256"] != digest(raw) or session["options"]["ema_decay"] is not None:
        raise ValueError("Training record or EMA policy differs")
    source_map = json.loads(read(checked(data["source_packet_map"])))
    descriptor = next(r for r in source_map["records"] if Path(r["path"]).name == "descriptor.py")
    checked(descriptor)
    samples = {}
    for entry in data["measurements"]:
        if "file" in entry:
            checked(entry["file"])
        elif entry.get("native_zero_outcome") is True and entry["intensity"] == 0:
            checked(entry["Root_outcome_authority"])
        else:
            raise ValueError("Missing measurement")
        samples[entry["id"]] = entry
    cells = {}
    rows = []
    selected = published["best_tested_control_id"]
    for pair in data["matched_pairs"]:
        cell, case = pair["arm_id"], pair["case_id"]
        off, on = (samples[pair[k]] for k in ("OFF_id", "ON_id"))
        gain = on["intensity"] - off["intensity"]
        if gain != pair["gain"] or case in cells.setdefault(cell, {}):
            raise ValueError("Inconsistent or duplicate matched case")
        cells[cell][case] = gain
        if cell == selected:
            rows.append(dict(case=case, render_seed=next(x["seed"] for x in protocol["cases"] if x["id"] == case),
                             off=off["intensity"], on=on["intensity"], gain=gain,
                             off_sha256=off["file"]["sha256"], on_sha256=on["file"]["sha256"]))
    if any(set(values) != set(manifest["cases"]) for values in cells.values()):
        raise ValueError("Every rate must cover every registered case")
    means = {cell: statistics.mean(values.values()) for cell, values in cells.items()}
    published_means = {r["control_id"]: r["mean_gain"] for r in published["all_candidate_means"]}
    import math
    if means.keys() != published_means.keys() or any(not math.isclose(mean, published_means[k], rel_tol=0, abs_tol=1e-15) for k, mean in means.items()):
        raise ValueError("Published rate means differ from retained first measurements")
    if max(means, key=means.get) != selected or cells[selected] != published["per_case_gains"]:
        raise ValueError("Released selection differs")
    return dict(current_product_pin=current, historical_product_commit=source["origins"]["music3-particle-sliders"]["vcs_info"]["commit_id"],
                core_commit=source["origins"]["particle-sliders-core"]["vcs_info"]["commit_id"],
                particlegan=source["engine"]["particlegan"]["version"], arm=selected,
                training_seed=session["options"]["seed"], horizon=session["options"]["steps"],
                completed_steps=native["completed_steps"], batch=session["options"]["batch"],
                checkpointing=session["options"]["checkpointing"], ema_decay=session["options"]["ema_decay"],
                teacher_cache_sha256=native["teacher_only_valid_set"]["teacher_tensors_sha256"],
                raw_sha256=digest(raw), historical_options=published["rate_overrides"],
                instrument=data["instrument_id"], separator_revision=data["native_source_revision"],
                descriptor_sha256=descriptor["sha256"], source_map_sha256=data["source_packet_map"]["sha256"],
                training_record_sha256=digest(raw.with_name("result.json")), original_session_sha256=decision["original_session"]["sha256"],
                result_sha256=digest(result_file), unique_wavs=sum("file" in m for m in samples.values()),
                native_zero_outcomes=sum(m.get("native_zero_outcome") is True for m in samples.values()),
                request_seconds=protocol["prospective_audio_request"]["audio_duration_seconds"],
                schedule="constant", strengths=[0.0,1.0], cases=rows, eight_rate_means=means,
                historical_mean=published["mean_effect_gain"], lm_score=None,
                waveform_off_exactness=None, sd_base=None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--retained", type=Path)
    source.add_argument("--native", type=Path)
    parser.add_argument("--split", choices=("development","held-out"), default="development")
    args = parser.parse_args()
    data = retained(args.product, args.retained) if args.retained else parse(args.product, args.native, args.split)
    print(json.dumps(data, sort_keys=True, indent=2))
