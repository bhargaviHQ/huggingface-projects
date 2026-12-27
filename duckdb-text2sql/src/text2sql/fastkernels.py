"""Install causal-conv1d on Kaggle without compiling it in every session.

Qwen3.5 runs its linear-attention layers through slow PyTorch code unless causal-conv1d and
flash-linear-attention are installed. causal-conv1d has no wheel for Kaggle's torch, so pip compiles
it, which took 25 minutes of GPU time per session in December 2026. This keeps the compiled wheel in
a private repository for build files, in a folder named after the torch build it was compiled against
(wheels/torch-<version>/), and installs it from there when the same torch comes back:

    python -m text2sql.fastkernels

Order: a saved wheel for this torch and Python; else compile, install and save the wheel. A wheel is
kept only if `causal_conv1d` then imports. Nothing here fails the notebook: without causal-conv1d
everything still runs, only slower. Needs HF_TOKEN for the private repository.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

REPO = "bhargavis/build-cache"
PACKAGE = "causal-conv1d"
WHEEL_PREFIX = "causal_conv1d-"
CHECK = "from causal_conv1d import causal_conv1d_fn"


def folder(torch_version: str) -> str:
    """Hub folder for wheels compiled against this torch build, e.g. wheels/torch-2.6.0+cu124."""
    return f"wheels/torch-{torch_version}"


def python_tag() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def pick(files: list[str], torch_folder: str, tag: str) -> str | None:
    """The newest saved wheel for this torch folder and Python tag."""
    names = sorted(f for f in files if f.startswith(torch_folder + "/") and Path(f).name.startswith(WHEEL_PREFIX)
                   and f"-{tag}-" in Path(f).name and f.endswith(".whl"))
    return names[-1] if names else None


class Hub:
    def __init__(self, repo: str = REPO):
        from huggingface_hub import HfApi

        self.api, self.repo = HfApi(), repo

    def files(self) -> list[str]:
        return self.api.list_repo_files(self.repo, repo_type="dataset")

    def download(self, name: str, to: Path) -> Path:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(self.repo, name, repo_type="dataset", local_dir=str(to)))

    def upload(self, path: Path, name: str) -> None:
        self.api.upload_file(path_or_fileobj=str(path), path_in_repo=name, repo_id=self.repo, repo_type="dataset",
                             commit_message=f"Compiled {path.name}")


def pip(*args: str) -> bool:
    return subprocess.run([sys.executable, "-m", "pip", *args]).returncode == 0


def imports() -> bool:
    return subprocess.run([sys.executable, "-c", CHECK]).returncode == 0


def install(torch_version: str, hub, work: Path, pip=pip, imports=imports, log=print) -> str:
    """'saved', 'compiled' or 'none'; hub is None when the Hub cannot be reached."""
    where, tag = folder(torch_version), python_tag()
    try:
        name = pick(hub.files(), where, tag) if hub else None
    except Exception as e:  # noqa: BLE001 - compiling is the fallback
        log(f"cannot list saved wheels: {type(e).__name__}: {e}")
        name = None
    if name:
        try:
            wheel = hub.download(name, work)
            if pip("install", "-q", str(wheel)) and imports():
                log(f"installed the saved {name}")
                return "saved"
            log(f"the saved {name} does not work here; compiling instead")
            pip("uninstall", "-y", "-q", PACKAGE)
        except Exception as e:  # noqa: BLE001
            log(f"cannot use the saved {name}: {type(e).__name__}: {e}; compiling instead")
    else:
        log(f"no saved wheel in {where} for {tag}; compiling (about 25 minutes on a T4)")

    out = work / "built"
    if not (pip("wheel", "-q", "--no-build-isolation", "--no-deps", PACKAGE, "-w", str(out))
            and (built := sorted(out.glob(WHEEL_PREFIX + "*.whl")))
            and pip("install", "-q", str(built[-1])) and imports()):
        log(f"{PACKAGE} not installed; using the slow path")
        return "none"
    if hub:
        try:
            hub.upload(built[-1], f"{where}/{built[-1].name}")
            log(f"saved {built[-1].name} to {where}")
        except Exception as e:  # noqa: BLE001 - the next session compiles again, nothing worse
            log(f"wheel not saved: {type(e).__name__}: {e}")
    return "compiled"


def main() -> None:
    try:
        import torch

        version = torch.__version__
    except Exception as e:  # noqa: BLE001
        print(f"no torch ({type(e).__name__}); {PACKAGE} not installed")
        return
    try:
        hub = Hub()
    except Exception as e:  # noqa: BLE001
        print(f"no Hub access ({type(e).__name__}); compiling without saving")
        hub = None
    with tempfile.TemporaryDirectory() as tmp:
        install(version, hub, Path(tmp))


if __name__ == "__main__":
    main()
