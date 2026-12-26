"""Try the frozen LM scorer on exactly the retained cell6 development audio."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from parse_run import checked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("core", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    selection = json.loads((args.archive/"root-existing-fourcase-audio-LR-selection-v1.json").read_text())
    result = json.loads(checked(selection["result"]).read_bytes())
    manifest = json.loads(checked(selection["bank_manifest"]).read_bytes())
    protocol = json.loads(checked(manifest["effect_protocol"]).read_bytes())
    selected = selection["best_tested_control_id"]
    files = {m["id"]: m["file"] for m in result["measurements"] if "file" in m}
    cases = {case["id"]: case for case in protocol["cases"]}
    dirs = []
    for pair in result["matched_pairs"]:
        if pair["arm_id"] != selected:
            continue
        case = cases[pair["case_id"]]
        folder = args.out/case["id"]
        folder.mkdir()
        dirs.append(folder)
        for key, name in [("OFF_id", "01_slider_neutral_base_zero.wav"), ("ON_id", "02_slider_Piano_plus1.wav")]:
            (folder/name).symlink_to(checked(files[pair[key]]))
        lyrics = case["lyrics"].replace("\n", " / ")
        (folder/"LISTEN.md").write_text(f"- lyrics: `{lyrics}`\n- seed: {case['seed']}\n- requested: {protocol['prospective_audio_request']['audio_duration_seconds']}s\n")
    # No archive asset is a matched positive-caption/no-adapter REF. Keep the
    # original identities. In particular, the trained ON cannot serve as REF.
    proc = subprocess.run([sys.executable, str(args.core/"scripts/lm_score.py"), "score", *map(str, dirs),
                           "--device", "cuda:0", "--cache_dir", str(args.out/"measurements"), "--out", str(args.out/"board.tsv")],
                          text=True, capture_output=True)
    verdicts = {}
    for folder in dirs:
        board = folder/"lm_scores.json"
        verdicts[folder.name] = json.loads(board.read_text())["verdict"] if board.is_file() else None
    print(json.dumps(dict(scorer_exit=proc.returncode, directories=len(dirs), verdicts=verdicts,
                         stderr=[line.replace(str(args.out), "archive-ladders") for line in proc.stderr.splitlines()],
                         qualified_ladders=sum(v=="PASS" for v in verdicts.values())), sort_keys=True))
    return 0 if len(dirs)==4 and all(v=="PASS" for v in verdicts.values()) else 1


if __name__=="__main__":
    sys.exit(main())
