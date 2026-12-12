import subprocess

import pytest
import torch

from music3 import sample


def test_mp3_hand_off_runs_native_stages_with_the_same_state(tmp_path, monkeypatch):
    pytest.importorskip("diffusers.modular_pipelines.minimax_music3")
    state = {"audios": torch.ones(1, 2, 4410) * .02}
    stages = []

    def semantic(root, device, artifact, options, scene, strength, seconds):
        assert root == tmp_path and device.type == "cpu" and artifact == "merged.safetensors"
        assert strength == .4 and seconds == 3 and scene["seed"] == 6
        return state

    class Stage:
        sampling_rate = 44100

        def __call__(self, *, state):
            return state

    def stage(root, device, block):
        stages.append(block.__name__)
        return Stage()

    monkeypatch.setattr(sample, "_semantic", semantic)
    monkeypatch.setattr(sample, "_stage", stage)
    path = tmp_path / "out.mp3"
    result = sample.render({"model":"minimax-music3","scene":{"modality":"audio","prompt":"soft strings",
                           "seed":6,"duration_sec":3}, "adapter":"merged.safetensors","strength":.4,
                           "output":str(path),"options":{"model_dir":str(tmp_path),"device":"cpu"}})
    assert stages == ["MiniMaxMusic3CoreDenoiseStep", "MiniMaxMusic3VocoderDecodeStep"]
    assert result == {"output":str(path),"nsfw_level":"safe"}
    assert subprocess.check_output(["ffprobe","-loglevel","error","-show_entries","stream=codec_name",
                                    "-of","csv=p=0",str(path)], text=True).strip() == "mp3"


def test_raw_worker_selects_original_deterministic_profile_in_isolation(tmp_path):
    import os
    import sys
    import zipfile
    raw = tmp_path / "raw.pt"
    with zipfile.ZipFile(raw, "w") as archive:
        archive.writestr("data.pkl", b"")
    code = """import sys
from music3.sample import _configure_raw_worker
from music3.native_assets import PROFILE, numerical_profile
_configure_raw_worker(sys.argv[1])
assert numerical_profile({'native_numerical_profile': PROFILE})['profile'] == PROFILE
"""
    subprocess.run([sys.executable, "-c", code, str(raw)], check=True,
                   env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))
