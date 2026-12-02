"""PEP 517 hooks for the separately installed Music3 native candidate."""
from contextlib import contextmanager, chdir
from pathlib import Path
import shutil
import subprocess
import tempfile

from setuptools import build_meta


@contextmanager
def staged_product():
    profile = Path(__file__).resolve().parent
    product = profile.parent
    with tempfile.TemporaryDirectory(prefix="music3-torch213-") as folder:
        stage = Path(folder)
        shutil.copytree(product / "music3", stage / "music3",
                        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name in ("LICENSE", "NOTICE"):
            shutil.copyfile(product / name, stage / name)
        shutil.copyfile(profile / "README.md", stage / "README.md")
        # The sdist contains the complete staged candidate and builds independently.
        metadata = (profile / "pyproject.toml").read_text().replace(
            'build-backend = "backend"\nbackend-path = ["."]', 'build-backend = "setuptools.build_meta"')
        (stage / "pyproject.toml").write_text(metadata)
        subprocess.run(["git", "apply", "--whitespace=error", str(profile / "profile.patch")],
                       cwd=stage, check=True)
        with chdir(stage):
            yield


def build_wheel(wheel_directory, config_settings=None, metadata_directory=None):
    output = str(Path(wheel_directory).resolve())
    metadata = str(Path(metadata_directory).resolve()) if metadata_directory else None
    with staged_product():
        return build_meta.build_wheel(output, config_settings, metadata)


def build_sdist(sdist_directory, config_settings=None):
    output = str(Path(sdist_directory).resolve())
    with staged_product():
        return build_meta.build_sdist(output, config_settings)
