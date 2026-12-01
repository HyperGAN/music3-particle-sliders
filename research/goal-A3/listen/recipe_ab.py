"""Build or score the registered held-out matched-strength recipe preference session."""
import argparse
import hashlib
import json
import math
import random
import shutil
import tempfile
from pathlib import Path

MATCH = ("case", "concept", "caption", "lyrics", "training_seed", "render_seed", "strength", "sampler")
CONCEPTS = {"piano": "crisper piano note attacks", "brightness": "a brighter whole mix"}


def build(manifest, output, seed):
    pairs = json.loads(manifest.read_text())
    registered = {c["id"]: c for c in json.loads((Path(__file__).parents[1]/"panels/cases.json").read_text())}
    rng = random.Random(seed)
    rng.shuffle(pairs)
    sides = ["a", "b"] * 10
    rng.shuffle(sides)
    if len(pairs) != 20 or output.exists():
        raise ValueError("Supply 20 matched held-out pairs and a new output directory")
    # Choose the trial cells before looking at either recipe's outputs. Each
    # concept contributes ten cases with training seed rotating through 1/2/3.
    expected = {(f"{concept}-hold-{1+i%8}", 1+i%3) for concept in CONCEPTS for i in range(10)}
    seen, trials, key = set(), [], []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staging = Path(tmp) / "session"
        clips = staging / "public/clips"
        clips.mkdir(parents=True)
        for i, (pair, side) in enumerate(zip(pairs, sides), 1):
            base, candidate = pair["baseline"], pair["candidate"]
            if any(base[k] != candidate[k] for k in MATCH):
                raise ValueError("Recipe comparison requires matched conditions")
            case = registered[base["case"]]
            if case["split"] != "held-out" or any(case[k] != base[k] for k in ("caption", "lyrics", "render_seed", "concept")):
                raise ValueError("Case outside the frozen held-out panel")
            if base["training_seed"] not in (1, 2, 3) or not 0 < base["strength"] <= 1 or not base["sampler"]:
                raise ValueError("Expected a declared seed, sampler and positive common strength")
            identity = (case["id"], base["training_seed"])
            if identity in seen:
                raise ValueError("Repeated matched listening trial")
            seen.add(identity)
            trial = {"id": f"t{i:02}", "question": f"Which clip better delivers {CONCEPTS[case['concept']]}?"}
            for clip, slot in [(candidate, side), (base, "b" if side == "a" else "a")]:
                src = manifest.parent / clip["path"]
                if src.suffix.lower() != ".wav":
                    raise ValueError("Supply finished PCM WAV files")
                with src.open("rb") as stream:
                    checksum = hashlib.file_digest(stream, "sha256").hexdigest()
                if checksum != clip["sha256"]:
                    raise ValueError("Listener input changed")
                dst = clips / (checksum + ".wav")
                if not dst.exists():
                    shutil.copyfile(src, dst)
                trial[slot] = "clips/" + dst.name
            trials.append(trial)
            key.append({"id": trial["id"], "candidate": side, "case": case["id"], "training_seed": base["training_seed"]})
        if seen != expected:
            raise ValueError("Manifest differs from the pre-registered twenty held-out comparisons")
        session = hashlib.sha256(json.dumps(trials, sort_keys=True).encode()).hexdigest()
        (staging/"public/session.json").write_text(json.dumps(dict(session=session, trials=trials)))
        (staging/"key.json").write_text(json.dumps(dict(session=session, trials=key)))
        shutil.copyfile(Path(__file__).with_name("index.html"), staging/"public/index.html")
        staging.rename(output)


def score(key_file, responses):
    key = json.loads(key_file.read_text())
    answers = [json.loads(line) for line in responses.read_text().splitlines() if line.strip()]
    truth = {t["id"]: t["candidate"] for t in key["trials"]}
    if len(truth) != 20 or len(answers) != 20 or {r["id"] for r in answers} != set(truth):
        raise ValueError("Need one response to every registered trial")
    if any(r["session"] != key["session"] or r["choice"] not in ("a", "b") or
           not all(r["played"].get(slot) is True for slot in ("a", "b")) for r in answers):
        raise ValueError("Invalid session, response or playback record")
    preferred = sum(r["choice"] == truth[r["id"]] for r in answers)
    return {"preferred": preferred, "total": 20, "one_sided_binomial_p": sum(math.comb(20,k) for k in range(preferred,21))/2**20,
            "preference_gate": preferred >= 15}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    b = commands.add_parser("build")
    b.add_argument("manifest", type=Path)
    b.add_argument("output", type=Path)
    b.add_argument("--seed", type=int, default=3)
    s = commands.add_parser("score")
    s.add_argument("key", type=Path)
    s.add_argument("responses", type=Path)
    args = cli.parse_args()
    if args.command == "build":
        build(args.manifest, args.output, args.seed)
    else:
        print(json.dumps(score(args.key, args.responses), sort_keys=True))
