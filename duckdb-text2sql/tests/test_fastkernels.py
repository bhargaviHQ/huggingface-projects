from pathlib import Path

import pytest

from text2sql import fastkernels
from text2sql.fastkernels import folder, install, pick, python_tag

TORCH = "2.6.0+cu124"
TAG = python_tag()
SAVED = f"{folder(TORCH)}/causal_conv1d-1.5.0-{TAG}-{TAG}-linux_x86_64.whl"


class FakeHub:
    def __init__(self, files=(), down=False):
        self.saved, self.down, self.uploads = list(files), down, []

    def files(self):
        if self.down:
            raise ConnectionError("hub is down")
        return self.saved

    def download(self, name, to):
        return Path(to) / Path(name).name

    def upload(self, path, name):
        if self.down:
            raise ConnectionError("hub is down")
        self.uploads.append(name)


class FakePip:
    """Records pip calls; 'wheel' writes a wheel file; works lists which steps succeed."""

    def __init__(self, works=("install", "wheel", "uninstall")):
        self.works, self.calls = works, []

    def __call__(self, *args):
        self.calls.append(args[0])
        if args[0] == "wheel" and "wheel" in self.works:
            out = Path(args[args.index("-w") + 1])
            out.mkdir(parents=True, exist_ok=True)
            (out / f"causal_conv1d-1.5.0-{TAG}-{TAG}-linux_x86_64.whl").write_text("")
        return args[0] in self.works


def test_pick_matches_torch_and_python():
    files = [SAVED, f"{folder('2.5.1+cu121')}/causal_conv1d-1.5.0-{TAG}-{TAG}-linux_x86_64.whl",
             f"{folder(TORCH)}/causal_conv1d-1.5.0-cp27-cp27-linux_x86_64.whl", "samples/x.jsonl"]
    assert pick(files, folder(TORCH), TAG) == SAVED
    assert pick(files, folder("2.7.0+cu126"), TAG) is None
    # the build in folder() names torch and CUDA, so a CUDA change does not reuse the wheel
    assert folder("2.6.0+cu124") != folder("2.6.0+cu126")


def test_a_saved_wheel_is_installed_without_compiling(tmp_path):
    pip = FakePip()
    assert install(TORCH, FakeHub([SAVED]), tmp_path, pip=pip, imports=lambda: True, log=print) == "saved"
    assert pip.calls == ["install"]


def test_a_wheel_is_compiled_and_saved_when_none_fits(tmp_path):
    hub, pip = FakeHub(), FakePip()
    assert install(TORCH, hub, tmp_path, pip=pip, imports=lambda: True, log=print) == "compiled"
    assert pip.calls == ["wheel", "install"] and hub.uploads == [SAVED]


def test_a_saved_wheel_that_does_not_import_is_replaced(tmp_path):
    results = iter([False, True])  # the saved wheel fails, the compiled one works
    hub, pip = FakeHub([SAVED]), FakePip()
    assert install(TORCH, hub, tmp_path, pip=pip, imports=lambda: next(results), log=print) == "compiled"
    assert pip.calls == ["install", "uninstall", "wheel", "install"]


@pytest.mark.parametrize("hub", [None, FakeHub(down=True)])
def test_no_hub_still_compiles(tmp_path, hub):
    assert install(TORCH, hub, tmp_path, pip=FakePip(), imports=lambda: True, log=print) == "compiled"


def test_a_failed_compile_is_not_an_error(tmp_path, capsys):
    hub = FakeHub()
    assert install(TORCH, hub, tmp_path, pip=FakePip(works=()), imports=lambda: True) == "none"
    assert hub.uploads == [] and "slow path" in capsys.readouterr().out


def test_main_without_torch_does_nothing(monkeypatch, capsys):
    import builtins

    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__",
                        lambda name, *a, **k: (_ for _ in ()).throw(ImportError(name)) if name == "torch"
                        else real(name, *a, **k))
    monkeypatch.setattr(fastkernels, "install", lambda *a, **k: pytest.fail("install without torch"))
    fastkernels.main()
    assert "no torch" in capsys.readouterr().out
