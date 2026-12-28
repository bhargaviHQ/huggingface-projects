"""The baseline on Kaggle: tests the sandbox there, then runs the models on the pilot tasks, or with TASKS=benchmark on all 210.

Put it in one cell of a notebook, with internet on. The CPU is enough: the models run in llama.cpp, from the
same 4-bit files as on the laptop. Results go to the notebook's output folder after each model,
and if one fails, its attempts so far.
"""

import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

REPO = "https://github.com/bhargaviHQ/huggingface-projects"
COMMIT = os.environ.get("COMMIT", "main")
WORK = Path(os.environ.get("WORK", "/tmp/baseline"))
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else WORK
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13700/llama-b13700-bin-ubuntu-{}.tar.gz"
MODELS = {  # size: revision and sha256 of unsloth/Qwen3.5-SIZE-GGUF
    "0.8B": ("6ab461498e2023f6e3c1baea90a8f0fe38ab64d0", "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517"),
    "2B": ("f6d5376be1edb4d416d56da11e5397a961aca8ae", "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223"),
    "4B": ("e87f176479d0855a907a41277aca2f8ee7a09523", "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),
}


def run(*args: str, **kwargs) -> None:
    print("$", *args, flush=True)
    subprocess.run(args, check=True, **kwargs)


def model_file(size: str) -> Path:
    revision, digest = MODELS[size]
    path = WORK / f"Qwen3.5-{size}-Q4_K_M.gguf"
    if not path.exists():
        url = f"https://huggingface.co/unsloth/Qwen3.5-{size}-GGUF/resolve/{revision}/{path.name}"
        run("curl", "-sSfL", "--retry", "3", "-o", str(path), url)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise RuntimeError(f"{path.name} is not the expected file")
    return path


def llama_server() -> Path:
    arch = {"x86_64": "x64", "aarch64": "arm64"}[platform.machine()]
    folder = WORK / "llama"
    if not folder.exists():
        with urllib.request.urlopen(LLAMA.format(arch), timeout=300) as answer, \
                tarfile.open(fileobj=answer, mode="r|gz") as tar:
            tar.extractall(folder, filter="data")
    server = next(folder.rglob("llama-server"))
    if subprocess.run([server, "--version"], capture_output=True).returncode == 0:
        return server
    print("the released llama-server does not start on this system: compiling it", flush=True)
    source = WORK / "llama-source"
    if not source.exists():
        run("git", "clone", "-q", "--depth", "1", "--branch", "b13700", "https://github.com/ggml-org/llama.cpp", str(source))
    run("cmake", "-S", str(source), "-B", str(source / "build"), "-DCMAKE_BUILD_TYPE=Release", "-DLLAMA_BUILD_TESTS=OFF",
        "-DLLAMA_BUILD_EXAMPLES=OFF", "-DLLAMA_OPENSSL=OFF", stdout=subprocess.DEVNULL)
    run("cmake", "--build", str(source / "build"), "--target", "llama-server", "-j", str(os.cpu_count()),
        stdout=subprocess.DEVNULL)
    return source / "build/bin/llama-server"


def baseline(size: str, server: Path, project: Path, env: dict[str, str], samples: str, steps: str,
             tasks: str) -> None:
    start = time.time()
    args = [server, "-m", model_file(size), "--host", "127.0.0.1", "--port", "8080", "-c", "12288", "-np", "3",
            "-ngl", "0", "--jinja", "--reasoning", "off", "--cache-ram", "0"]
    with (WORK / f"server-{size}.log").open("w") as log, subprocess.Popen(args, stdout=log, stderr=log) as process:
        try:
            for _ in range(180):
                try:
                    urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5).close()
                    break
                except OSError:
                    if process.poll() is not None:
                        break
                    time.sleep(1)
            else:
                process.kill()
            if process.poll() is not None:
                raise RuntimeError(f"the server did not start: {Path(log.name).read_text()[-2000:]}")
            name = f"qwen3.5-{size.lower()}-q4" + ("" if steps == "1" else f"-{steps}steps")
            look = ["--look-first"] if os.environ.get("LOOK_FIRST") else []
            name += "-look" if look else ""
            name += "" if tasks == "pilot" else f"-{tasks}"
            try:
                run(sys.executable, "-m", "shell_agent.baseline", name, "--samples", samples,
                    "--steps", steps, "--tasks", tasks, *look, cwd=project, env=env)
            finally:  # after an error, the attempts so far
                for kept in (project / "results").glob(f"baseline-{name}.*"):
                    shutil.copy(kept, OUT)
        finally:
            process.terminate()
    print(f"{size}: {(time.time() - start) / 60:.1f} minutes", flush=True)


def main() -> None:
    WORK.mkdir(parents=True, exist_ok=True)
    repo = WORK / "repo"
    if not repo.exists():
        run("git", "clone", "-q", "--filter=blob:none", REPO, str(repo))
        run("git", "-C", str(repo), "checkout", "-q", COMMIT)
        run("git", "-C", str(repo), "log", "-1", "--format=%H %s")
    project = repo / "shell-agent"
    env = {**os.environ, "SHELL_AGENT_SANDBOX": "user", "PYTHONPATH": str(project / "src")}
    run(sys.executable, "-m", "pip", "install", "-q", "pytest", "pytest-xdist")
    run(sys.executable, "-m", "pytest", "-q", "-n", "3", "-p", "no:cacheprovider", "tests/test_usersandbox.py",
        "tests/test_runner.py", "tests/test_effects.py", "tests/test_all_tasks.py", cwd=project, env=env)
    server = llama_server()
    for size in os.environ.get("SIZES", "0.8B 2B 4B").split():
        baseline(size, server, project, env, os.environ.get("SAMPLES", "5"), os.environ.get("STEPS", "1"),
                 os.environ.get("TASKS", "pilot"))


if __name__ == "__main__":
    main()
