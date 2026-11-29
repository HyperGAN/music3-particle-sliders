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
