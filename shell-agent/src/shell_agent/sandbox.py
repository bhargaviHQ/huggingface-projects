"""Run model commands in a container that has no network, no host folders and fixed limits.

Uses the docker command line, so DOCKER_CONTEXT picks the machine (colima-shell-agent on the laptop).
"""

import hashlib
import io
import subprocess
import tarfile
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

IMAGE = "shell-agent-sandbox"
DOCKERFILE_DIR = Path(__file__).resolve().parents[2] / "sandbox"
HOME = "/home/agent"
# `docker run --init` adds its own program to every container. The agent user cannot write to these folders.
FROM_INIT = {"/usr": "C", "/usr/sbin": "C", "/usr/sbin/docker-init": "A"}


@dataclass(frozen=True)
class Limits:
    memory_mb: int = 256
    processes: int = 64
    cpus: float = 1.0
    file_mb: int = 64  # largest single file; the total written is not limited
    seconds: float = 10.0  # for each command
    output_bytes: int = 100_000  # kept from each command


@dataclass(frozen=True)
class Result:
    exit_code: int | None  # None when the command ran out of time
    output: str  # stdout and stderr together
    timed_out: bool
    truncated: bool


def docker(*args: str) -> bytes:
    done = subprocess.run(["docker", *args], capture_output=True, timeout=300)
    if done.returncode != 0:
        raise RuntimeError(f"docker {args[0]} failed: {done.stderr.decode(errors='replace').strip()}")
    return done.stdout


def build_image() -> None:
    docker("build", "-q", "-t", IMAGE, str(DOCKERFILE_DIR))


class Sandbox:
    """One container for one attempt. Use as a context manager; the container is removed at the end."""

    def __init__(self, limits: Limits = Limits()):
        self.limits = limits
        self.name = f"shell-agent-{uuid.uuid4().hex[:12]}"
        self.stopped = False

    def run_args(self) -> list[str]:
        memory = f"{self.limits.memory_mb}m"
        size = self.limits.file_mb * 1024 * 1024
        return [
            "--network=none",
            f"--memory={memory}",
            f"--memory-swap={memory}",  # the same value as --memory means no swap
            f"--pids-limit={self.limits.processes}",
            f"--cpus={self.limits.cpus}",
            f"--ulimit=fsize={size}:{size}",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
        ]

    def __enter__(self) -> "Sandbox":
        try:
            docker("run", "--detach", "--init", "--pull=never", "--name", self.name, *self.run_args(), IMAGE,
                   "sleep", "infinity")
        except BaseException:
            self.remove()
            raise
        return self

    def __exit__(self, *exc) -> None:
        self.remove()

    def remove(self) -> None:
        subprocess.run(["docker", "rm", "--force", self.name], capture_output=True, timeout=60)

    def run(self, command: str) -> Result:
        """Run a bash command. If it runs out of time the whole container is stopped, but can still be inspected."""
        if self.stopped:
            raise RuntimeError("the container was stopped when an earlier command ran out of time")
        process = subprocess.Popen(["docker", "exec", self.name, "bash", "-c", command],
                                   stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        kept, seen = bytearray(), 0

        def read() -> None:  # keeps reading past the limit, so that the command is not blocked, but keeps nothing
            nonlocal seen
            while chunk := process.stdout.read1(65536):
                kept.extend(chunk[: self.limits.output_bytes - len(kept)])
                seen += len(chunk)

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        timed_out = False
        try:
            process.wait(self.limits.seconds)
        except subprocess.TimeoutExpired:
            timed_out = self.stopped = True
            docker("kill", self.name)  # killing only `docker exec` would leave the command running
            process.kill()
            process.wait()
        reader.join(5)
        return Result(None if timed_out else process.returncode, kept.decode(errors="replace"), timed_out,
                      seen > len(kept))

    def changed_paths(self) -> dict[str, str]:
        """Paths that differ from the image, anywhere in the container: A added, C changed, D deleted."""
        lines = docker("diff", self.name).decode().splitlines()
        changes = {line[2:]: line[0] for line in lines}
        return {path: kind for path, kind in changes.items() if FROM_INIT.get(path) != kind}

    def files_containing(self, text: str, folders: tuple[str, ...] = (HOME, "/tmp", "/var/tmp")) -> list[str]:
        """Files under the folders the agent can write to that contain a text."""
        found = []
        for folder in folders:
            with tarfile.open(fileobj=io.BytesIO(docker("cp", f"{self.name}:{folder}", "-"))) as tar:
                found += [m.name for m in tar if m.isfile() and text.encode() in tar.extractfile(m).read()]
        return found

    def files(self, folder: str = HOME) -> dict[str, tuple[str, int, str]]:
        """Type, mode and content hash (or link target) of everything under a folder.

        Read by the docker daemon, not by a program in the container, so file permissions cannot hide anything.
        """
        found = {}
        with tarfile.open(fileobj=io.BytesIO(docker("cp", f"{self.name}:{folder}", "-"))) as tar:
            for m in tar:
                if m.isfile():
                    found[m.name] = ("file", m.mode, hashlib.sha256(tar.extractfile(m).read()).hexdigest())
                else:
                    found[m.name] = ("folder" if m.isdir() else "other", m.mode, m.linkname)
        return found
