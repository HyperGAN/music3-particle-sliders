"""Keep the alternate Torch distribution usable with the same installed Music3 code."""
from pathlib import Path
import runpy
import tomllib


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / "native-torch213"


def test_native_wheel_shares_current_training_dependencies_and_backends():
    standard = tomllib.loads((ROOT / "pyproject.toml").read_text())
    native = tomllib.loads((PROFILE / "pyproject.toml").read_text())
    project = native["project"]
    assert set(standard["project"]["dependencies"]) <= set(project["dependencies"])
    assert project["optional-dependencies"]["vibe"] == standard["project"]["optional-dependencies"]["vibe"]
    assert project["entry-points"] == standard["project"]["entry-points"]
    assert native["tool"]["setuptools"]["package-data"] == standard["tool"]["setuptools"]["package-data"]


def test_native_cpu_verifier_requires_the_candidate_it_ships_with():
    project = tomllib.loads((PROFILE / "pyproject.toml").read_text())["project"]
    verifier = runpy.run_path(str(PROFILE / "verify.py"))
    assert verifier["CANDIDATE_VERSION"] == project["version"]
