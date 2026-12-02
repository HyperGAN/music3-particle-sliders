"""Research-tool controls; generated sounds and selections carry no listener evidence."""
import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from brightness import brightness
from parse_run import digest
from listen.recipe_ab import build, score


def test_brightness_direction_and_gain_invariance(tmp_path):
    rate = 44100
    for hz, vol in [(250,.2),(6000,.2),(6000,.01)]:
        t = np.arange(rate)/rate
        x = vol*np.sin(2*np.pi*hz*t)
        path = tmp_path/f"{hz}-{vol}.wav"
        sf.write(path,np.stack([x,-x],axis=1),rate,subtype="FLOAT")
        expected = 0.0 if hz < 4000 else 1.0
        assert math.isclose(brightness(path),expected,abs_tol=.001)


def test_matched_trials_blinding_and_frozen_cutoff(tmp_path):
    rows = json.loads((Path(__file__).with_name("panels")/"cases.json").read_text())
    held = [c for c in rows if c["split"] == "held-out"]
    pairs = []
    for i in range(20):
        j = i % 10
        case = held[(i//10)*8 + j%8]
        common = {k:case[k] for k in ("concept","caption","lyrics","render_seed")}
        common.update(case=case["id"],training_seed=1+j%3,strength=0.5,sampler="fixture")
        pair = {}
        for k in ("baseline","candidate"):
            path = tmp_path/f"{i}-{k}.wav"
            x = np.array([.1,-.1]) * (1 if k == "candidate" else .5)
            sf.write(path,x,44100)
            pair[k] = dict(common,path=path.name,sha256=digest(path))
        pairs.append(pair)
    manifest = tmp_path/"pairs.json"
    manifest.write_text(json.dumps(pairs))
    output = tmp_path/"build"
    build(manifest,output,3)
    assert not (output/"public/key.json").exists()
    public = json.loads((output/"public/session.json").read_text())
    assert all(set(t) == {"id","a","b","question"} for t in public["trials"])
    key = json.loads((output/"key.json").read_text())
    responses = tmp_path/"fixture.jsonl"
    for n in [14,15,20]:
        records = []
        for i,t in enumerate(key["trials"]):
            candidate = t["candidate"]
            choice = candidate if i<n else ("a" if candidate == "b" else "b")
            records.append(dict(session=key["session"],id=t["id"],choice=choice,played=dict(a=True,b=True)))
        responses.write_text("\n".join(map(json.dumps,records)))
        result = score(output/"key.json",responses)
        assert result["preferred"] == n and result["preference_gate"] == (n>=15)
    responses.write_text(responses.read_text().splitlines()[0])
    with pytest.raises(ValueError,match="every registered"):
        score(output/"key.json",responses)
    bad = copy.deepcopy(pairs)
    bad[0]["candidate"]["render_seed"] += 1
    manifest.write_text(json.dumps(bad))
    with pytest.raises(ValueError,match="matched conditions"):
        build(manifest,tmp_path/"bad-build",3)
