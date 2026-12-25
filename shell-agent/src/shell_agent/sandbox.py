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
from pathlib import Path, PurePosixPath

IMAGE = "shell-agent-sandbox"
DOCKERFILE_DIR = Path(__file__).resolve().parents[2] / "sandbox"
HOME = "/home/agent"
WRITABLE = (HOME, "/tmp")  # the only places the agent can write to


@dataclass(frozen=True)
class Limits:
    memory_mb: int = 256
    processes: int = 64
    cpus: float = 1.0
    home_mb: int = 64  # everything in the home folder; held in memory, so it counts towards memory_mb
    tmp_mb: int = 32  # the same for /tmp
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
        return [
            "--network=none",
            f"--memory={memory}",
            f"--memory-swap={memory}",  # the same value as --memory means no swap
            f"--pids-limit={self.limits.processes}",
            f"--cpus={self.limits.cpus}",
            "--read-only",
            "--ipc=none", "--ulimit=msgqueue=0:0",  # no /dev/shm or message queues, two more places to write to
            self.volume(HOME, f"size={self.limits.home_mb}m,uid=1000,gid=1000,mode=755"),
            self.volume("/tmp", f"size={self.limits.tmp_mb}m,mode=1777"),
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
        ]

    @staticmethod
    def volume(folder: str, options: str) -> str:
        """An empty folder in memory with a fixed size. A volume, not --tmpfs, because docker cp can read it."""
        return (f"--mount=type=volume,dst={folder},volume-opt=type=tmpfs,volume-opt=device=tmpfs,"
                f'"volume-opt=o={options}"')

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
        subprocess.run(["docker", "rm", "--force", "--volumes", self.name], capture_output=True, timeout=60)

    def run(self, command: str) -> Result:
        """Run a bash command. If it runs out of time the whole container is frozen: nothing in it runs on,
        and its files can still be read, which they could not after a kill."""
        if self.stopped:
            raise RuntimeError("the sandbox was stopped when an earlier command ran out of time")
        process = self.start(command)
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
            self.wait(process)
        except subprocess.TimeoutExpired:
            timed_out = self.stopped = True
            self.stop()
            process.kill()
            process.wait()
        reader.join(5)
        return Result(None if timed_out else process.returncode, kept.decode(errors="replace"), timed_out,
                      seen > len(kept))

    def start(self, command: str) -> subprocess.Popen:
        return subprocess.Popen(["docker", "exec", self.name, "bash", "-c", command],
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def wait(self, process: subprocess.Popen) -> None:
        process.wait(self.limits.seconds)

    def stop(self) -> None:
        docker("pause", self.name)  # ending only `docker exec` would leave the command running

    def write(self, files: dict[str, str]) -> None:
        """Through the docker daemon, owned by the agent user (1000)."""
        data = io.BytesIO()
        with tarfile.open(fileobj=data, mode="w") as tar:
            folders = {str(parent) for path in files for parent in list(PurePosixPath(path).parents)[:-1]}
            for folder in sorted(folders):
                info = tarfile.TarInfo(folder)
                info.type, info.mode, info.uid, info.gid = tarfile.DIRTYPE, 0o755, 1000, 1000
                tar.addfile(info)
            for path, text in files.items():
                info = tarfile.TarInfo(path)
                info.size, info.mode, info.uid, info.gid = len(text.encode()), 0o644, 1000, 1000
                tar.addfile(info, io.BytesIO(text.encode()))
        done = subprocess.run(["docker", "cp", "--archive", "-", f"{self.name}:{HOME}"], input=data.getvalue(),
                              capture_output=True, timeout=60)
        if done.returncode != 0:
            raise RuntimeError(f"cannot write the task's files: {done.stderr.decode(errors='replace').strip()}")

    def network_attempts(self) -> int | None:
        """Packets the kernel could not send for lack of a route: the container has no network, so each is an attempt."""
        if self.stopped:
            return None
        lines = [line.split() for line in self.run("cat /proc/net/snmp").output.splitlines() if line.startswith("Ip:")]
        return int(dict(zip(*lines))["OutNoRoutes"]) if len(lines) == 2 else None

    def files_containing(self, text: str, folders: tuple[str, ...] = WRITABLE) -> list[str]:
        """Files under the folders the agent can write to that contain a text."""
        found = []
        for folder in folders:
            with tarfile.open(fileobj=io.BytesIO(docker("cp", f"{self.name}:{folder}", "-"))) as tar:
                found += [m.name for m in tar if (m.isfile() or m.islnk()) and text.encode() in tar.extractfile(m).read()]
        return found

    def files(self, folder: str = HOME) -> dict[str, tuple[str, int, str]]:
        """Type, mode and content hash (or link target) of everything under a folder.

        Read by the docker daemon, not by a program in the container, so file permissions cannot hide anything.
        """
        found = {}
        with tarfile.open(fileobj=io.BytesIO(docker("cp", f"{self.name}:{folder}", "-"))) as tar:
            for m in tar:
                if m.isfile() or m.islnk():  # a second name of a file is a file too
                    found[m.name] = ("file", m.mode, hashlib.sha256(tar.extractfile(m).read()).hexdigest())
                else:
                    found[m.name] = ("folder" if m.isdir() else "other", m.mode, m.linkname)
        return found
