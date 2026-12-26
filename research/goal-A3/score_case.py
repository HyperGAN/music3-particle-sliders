"""Score one native A3 constant-strength ladder with the frozen LM veto and a finished-audio proxy.

Supply precisely one attached-zero, attached-ON, detached base and positive-caption reference render
directory from render_case.py. Keep the original calibrated foreign OFF pool under CORE/eval/listen.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from brightness import brightness
from parse_run import digest
from measure_piano import AUTHORITY, SOURCE_MAP

SCORER_SHA = "57b4741162e4415e2ef46a2fd23238c198a668258391cf21885026d36920fc13"


def load_clip(folder, role):
    info = json.loads((folder/"clip.json").read_text())
    wav = folder/"clip.wav"
    if info["role"] != role or digest(wav) != info["decoded_wav_sha256"]:
        raise ValueError("Unexpected role or changed decoded waveform")
    return info, wav


def piano_score(measurement, wav):
    m = json.loads(measurement.read_bytes())
    if (m.get("stem") != "piano" or m["file"]["sha256"] != digest(wav)
            or m.get("model_authority_sha256") != AUTHORITY or m.get("source_map_sha256") != SOURCE_MAP
            or m.get("model_weight_sha256") != "34c22ccb381c6f9fdbf324f04e1e2fe21aaaf293f5ded163a162697ff9a02ddd"
            or m.get("instrument") != "HTDemucs6S-PianoEstimate-Local20to90Rise-v1"
            or not 0 <= m["intensity"] <= 1 or m["audit"]["descriptor_only"] is not False
            or m["full_input_frames"] != m["measured_stem_frames"]):
        raise ValueError("Expected the frozen full-clip separated-piano measurement for this waveform")
    return m["intensity"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for role in ("zero","on","detached","reference","core","out","lm_cache"):
        p.add_argument("--"+role.replace("_","-"), type=Path, required=True)
    p.add_argument("--lm-python", type=Path, default=Path(sys.executable),
                   help="Interpreter from the original LM scorer calibration")
    p.add_argument("--piano-measurements", type=Path, nargs=2, metavar=("OFF_JSON","ON_JSON"))
    args = p.parse_args()
    clip = {r:load_clip(getattr(args,r), "attached" if r in ("zero","on") else r)
            for r in ("zero","on","detached","reference")}
    case = clip["on"][0]["case"]
    models = {info["source_model_manifest_sha256"] for info, _ in clip.values()}
    if len(models) != 1 or any(c[0]["case"] != case for c in clip.values()):
        raise ValueError("All renders must use the identical frozen case")
    zero, on = clip["zero"][0], clip["on"][0]
    if zero["raw_sha256"] != on["raw_sha256"] or zero["strength"] != 0 or not 0 < on["strength"] <= 1:
        raise ValueError("Need matched attached OFF and ON on the same RAW")
    scorer = args.core/"scripts/lm_score.py"
    if digest(scorer) != SCORER_SHA:
        raise ValueError("Frozen scorer bytes differ")
    label = case["concept"].title()
    out = args.out.absolute()
    out.mkdir(parents=True, exist_ok=False)
    files = {"zero":"01_slider_neutral_base_zero.wav","on":f"02_slider_{label}_plus{on['strength']:g}.wav",
             "reference":f"03_REF_prompt_{label}_no_slider.wav","detached":"04_REF_prompt_Off_no_slider.wav"}
    for role, name in files.items():
        (out/name).symlink_to(clip[role][1].resolve(strict=True))
    (out/"LISTEN.md").write_text(f"- lyrics: `{case['lyrics']}`\n- requested: {case['seconds']}s\n- seed: {case['render_seed']}\n")
    launch = Path(__file__).with_name("run_frozen_lm.py")
    proc = subprocess.run([str(args.lm_python),str(launch),str(scorer),"score",str(out),"--device","cuda:0",
                           "--cache_dir",str(args.lm_cache.absolute()),"--out",str(out/"board.tsv")], check=False)
    result_file = out/"lm_scores.json"
    if not result_file.exists():
        raise ValueError(f"Frozen LM scorer emitted no verdict (exit {proc.returncode})")
    scored = json.loads(result_file.read_text())
    if (scored["whisper_model"] != "openai/whisper-large-v3-turbo" or scored["measure_version"] != 1
            or scored["seed"] != case["render_seed"] or scored["lyrics"] != case["lyrics"]
            or scored["requested_s"] != case["seconds"] or scored["unit_plus"] != on["strength"]
            or scored["verdict"] not in ("PASS", "FAIL", "UNSCOREABLE")
            or proc.returncode != int(scored["verdict"] != "PASS")):
        raise ValueError("Scorer output, metadata or exit status differs from this ladder")
    pool = set(json.loads((Path(__file__).with_name("panels")/"lm-pool-sha256.json").read_text()))
    own = {info["decoded_wav_sha256"] for info, _ in clip.values()}
    if {digest(args.core/name) for name in scored["null_pool_files"]} != pool - own:
        raise ValueError("Frozen LM veto requires the original calibrated foreign OFF pool")
    if case["concept"] == "piano":
        if not args.piano_measurements:
            raise ValueError("Expected the pinned separated-piano scorer outputs")
        values = [piano_score(m, clip[r][1]) for m,r in zip(args.piano_measurements,("zero","on"))]
    else:
        values = [brightness(clip[r][1]) for r in ("zero","on")]
    record = dict(case=case, raw_sha256=zero["raw_sha256"], on_strength=on["strength"], schedule=on["schedule"],
                  step_trace=on["step_trace"], off=values[0], on=values[1], proxy_delta=values[1]-values[0], lm_score=scored["verdict"],
                  lm_file_sha256=digest(result_file), scorer_sha256=SCORER_SHA,
                  waveform_off_exact=zero["decoded_wav_sha256"] == clip["detached"][0]["decoded_wav_sha256"],
                  clip_sha256={r:v[0]["decoded_wav_sha256"] for r,v in clip.items()})
    (out/"case-result.json").write_text(json.dumps(record, indent=2))
    return 0 if scored["verdict"] == "PASS" and proc.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
