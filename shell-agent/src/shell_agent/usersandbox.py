"""A sandbox for machines without docker or namespaces, such as Kaggle. Needs root, and Linux on x86-64 or arm64.

Each sandbox has a user and a root folder (chroot) of its own, with the files of the same image as the container.
A system call filter refuses every new socket, and counts the ones for the internet as network attempts.

Weaker than the container: the memory limit is for each process and not for all together, processor time is not
limited, and the size of the folders is checked ten times a second, so a command can go over it for a moment.
There is no /proc, so <( ) and /dev/stdout do not work.
"""

import atexit
import fcntl
import hashlib
import itertools
import os
import select
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .rootfs import build
from .sandbox import HOME, WRITABLE, Limits, Sandbox

FOLDER = Path("/var/lib/shell-agent")
NOTIFY_RECV, NOTIFY_SEND = 0xC0502100, 0xC0182101
ENETUNREACH = 101
_numbers = itertools.count()
_building = threading.Lock()
_free_roots: list[Path] = []  # root folders of finished sandboxes, emptied

# Runs as root in a process of its own: takes the limits, enters the root folder, becomes the user, installs the
# filter, hands the filter's listener to the parent, and becomes the command.
LAUNCH = r"""
import array, ctypes, os, platform, resource, signal, socket, struct, sys
root, uid, memory, processes, file_size, command = sys.argv[1], *map(int, sys.argv[2:6]), sys.argv[6]
parent = socket.socket(fileno=int(sys.argv[7]))
parent.set_inheritable(False)
libc = ctypes.CDLL(None, use_errno=True)
def must(result):
    if result < 0:
        raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))
    return result
machine = platform.machine()
arch, seccomp, new_socket = {"x86_64": (0xC000003E, 317, 41), "aarch64": (0xC00000B7, 277, 198)}[machine]
# io_uring_setup can open sockets; shared memory, semaphores and message queues are places outside the folders
refused = [425] + {"x86_64": [29, 64, 68, 240], "aarch64": [194, 190, 186, 180]}[machine]
for kind, value in ((resource.RLIMIT_AS, memory), (resource.RLIMIT_FSIZE, file_size), (resource.RLIMIT_CORE, 0),
                    (resource.RLIMIT_MSGQUEUE, 0), (resource.RLIMIT_NPROC, processes)):
    resource.setrlimit(kind, (value, value))
os.chroot(root)
os.chdir("/home/agent")
os.umask(0o022)
os.setgroups([])
os.setresgid(uid, uid, uid)
os.setresuid(uid, uid, uid)
must(libc.prctl(1, signal.SIGKILL, 0, 0, 0))  # end with the parent
must(libc.prctl(38, 1, 0, 0, 0))              # no new privileges
LOAD, EQ, GE, RET = 0x20, 0x15, 0x35, 0x06
ALLOW, REFUSE, NOTIFY = 0x7FFF0000, 0x00050001, 0x7FC00000
n = len(refused)
code = [(LOAD, 0, 0, 4), (EQ, 1, 0, arch), (RET, 0, 0, REFUSE),
        (LOAD, 0, 0, 0), (GE, n + 6, 0, 0x40000000),                       # x32 numbers
        *((EQ, n + 5 - i, 0, number) for i, number in enumerate(refused)),
        (EQ, 1, 0, new_socket), (RET, 0, 0, ALLOW),
        (LOAD, 0, 0, 16), (EQ, 1, 0, 2), (EQ, 0, 1, 10), (RET, 0, 0, NOTIFY),  # IPv4 and IPv6
        (RET, 0, 0, REFUSE)]
raw = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *c) for c in code))
class Program(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
program = Program(len(code), ctypes.cast(raw, ctypes.c_void_p))
listener = must(libc.syscall(seccomp, 1, 8, ctypes.byref(program)))
parent.sendmsg([b"x"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [listener]))])
os.execve("/bin/bash", ["bash", "-c", command], {
    "HOME": "/home/agent", "HOSTNAME": "sandbox",
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"})
"""


def _read(path: str) -> bytes | None:
    """The content of a regular file, without following a link or waiting on a pipe put in its place."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with open(fd, "rb") as f:
        return f.read() if stat.S_ISREG(os.fstat(fd).st_mode) else None


class UserSandbox(Sandbox):
    def __init__(self, limits: Limits = Limits()):
        super().__init__(limits)
        self.uid = 1_000_000 + (os.getpid() % 100_000) * 10_000 + next(_numbers) % 10_000
        self.root: Path | None = None
        self.sockets = 0  # how often a command asked for an internet socket

    def __enter__(self) -> "UserSandbox":
        try:
            self.root = _free_roots.pop() if _free_roots else new_root()
            for folder, mode in ((HOME, 0o755), ("/tmp", 0o1777)):
                path = self.path(folder)
                path.mkdir()
                path.chmod(mode)
            os.chown(self.path(HOME), self.uid, self.uid)
            for file, line in (("passwd", f"agent:x:{self.uid}:{self.uid}::{HOME}:/bin/bash"),
                               ("group", f"agent:x:{self.uid}:")):
                target = self.path(f"/etc/{file}")
                text = "".join(x for x in target.read_text().splitlines(True) if not x.startswith("agent:"))
                target.unlink()  # not written in place: the file is shared by all root folders
                target.write_text(f"{text}{line}\n")
        except BaseException:
            self.remove()
            raise
        return self

    def path(self, inside: str) -> Path:
        return self.root / inside.lstrip("/")

    def remove(self) -> None:
        if self.root is None:
            return
        self.stop()
        for folder in WRITABLE:
            shutil.rmtree(self.path(folder), ignore_errors=True)
        if not any(self.path(folder).exists() for folder in WRITABLE):
            _free_roots.append(self.root)
        self.root = None

    def stop(self) -> None:
        """End every process of the user, in one system call, so that nothing can start others in between."""
        subprocess.run(["setpriv", f"--reuid={self.uid}", f"--regid={self.uid}", "--clear-groups",
                        "bash", "-c", "kill -KILL -1"], capture_output=True, timeout=30)

    def start(self, command: str) -> subprocess.Popen:
        ours, theirs = socket.socketpair()
        mb = 1024 * 1024
        numbers = (self.uid, self.limits.memory_mb * mb, self.limits.processes, self.limits.home_mb * mb)
        with ours, theirs:
            process = subprocess.Popen(
                [sys.executable, "-I", "-S", "-c", LAUNCH, str(self.root), *map(str, numbers), command,
                 str(theirs.fileno())],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={},
                pass_fds=[theirs.fileno()])
            theirs.close()
            ours.settimeout(30)
            _, fds, _, _ = socket.recv_fds(ours, 1, 1)
        if not fds:
            raise RuntimeError(f"the sandbox did not start: {process.communicate()[0].decode(errors='replace')[-500:]}")
        threading.Thread(target=self.refuse_sockets, args=(fds[0],), daemon=True).start()
        return process

    def refuse_sockets(self, listener: int) -> None:
        """Answer every request for an internet socket with "Network is unreachable", until all processes ended."""
        waiting = select.poll()
        waiting.register(listener, select.POLLIN)
        try:
            while waiting.poll()[0][1] & select.POLLIN:
                request = bytearray(80)
                try:
                    fcntl.ioctl(listener, NOTIFY_RECV, request)
                    self.sockets += 1
                    fcntl.ioctl(listener, NOTIFY_SEND, struct.pack("=QqiI", *struct.unpack_from("=Q", request), 0,
                                                                   -ENETUNREACH, 0))
                except OSError:  # the process ended while it waited
                    continue
        finally:
            os.close(listener)

    def wait(self, process: subprocess.Popen) -> None:
        end = time.monotonic() + self.limits.seconds
        while True:
            try:
                process.wait(max(0.0, min(0.1, end - time.monotonic())))
                return
            except subprocess.TimeoutExpired:
                if time.monotonic() >= end:
                    raise
            if any(self.used(folder) > mb * 1024 * 1024
                   for folder, mb in ((HOME, self.limits.home_mb), ("/tmp", self.limits.tmp_mb))):
                self.stop()  # in the container the disk is full instead

    def used(self, folder: str) -> int:
        total = 0
        for where, _, names in os.walk(self.path(folder)):
            for name in names:
                try:
                    total += os.lstat(os.path.join(where, name)).st_blocks * 512
                except OSError:
                    pass
        return total

    def write(self, files: dict[str, str]) -> None:
        home = self.path(HOME)
        for name, text in files.items():
            path = home / name
            for folder in reversed(path.relative_to(home).parents[:-1]):
                if not (home / folder).exists():
                    (home / folder).mkdir()
                    (home / folder).chmod(0o755)
                    os.chown(home / folder, self.uid, self.uid)
            path.write_bytes(text.encode())
            path.chmod(0o644)
            os.chown(path, self.uid, self.uid)

    def network_attempts(self) -> int | None:
        return None if self.stopped else self.sockets  # not known after a timeout, as in the container

    def entries(self, folder: str):
        """(name, path, stat) of a folder and everything in it, with names as docker gives them."""
        top = self.path(folder)
        yield top.name, str(top), os.lstat(top)
        for where, folders, names in os.walk(top):
            for name in [*folders, *names]:
                path = os.path.join(where, name)
                try:
                    yield os.path.relpath(path, top.parent), path, os.lstat(path)
                except FileNotFoundError:
                    pass

    def files(self, folder: str = HOME) -> dict[str, tuple[str, int, str]]:
        found = {}
        for name, path, info in self.entries(folder):
            mode = stat.S_IMODE(info.st_mode)
            content = _read(path) if stat.S_ISREG(info.st_mode) else None
            if content is not None:
                found[name] = ("file", mode, hashlib.sha256(content).hexdigest())
            elif stat.S_ISDIR(info.st_mode):
                found[name] = ("folder", mode, "")
            else:
                found[name] = ("other", mode, os.readlink(path) if stat.S_ISLNK(info.st_mode) else "")
        return found

    def files_containing(self, text: str, folders: tuple[str, ...] = WRITABLE) -> list[str]:
        return [name for folder in folders for name, path, info in self.entries(folder)
                if stat.S_ISREG(info.st_mode) and text.encode() in (_read(path) or b"")]


def new_root() -> Path:
    """A root folder that shares its files with the unpacked image, by hard links. Only root can change them."""
    if os.geteuid() != 0:
        raise RuntimeError("this sandbox needs root, to change to another user")
    with _building:  # one download, also when several threads start at once
        base = build(FOLDER)
    root = Path(tempfile.mkdtemp(dir=FOLDER, prefix="root-"))
    atexit.register(shutil.rmtree, root, ignore_errors=True)
    subprocess.run(["cp", "-al", f"{base}/.", str(root)], check=True)
    root.chmod(0o755)
    for folder in WRITABLE:  # made again, empty, for each sandbox
        shutil.rmtree(root / folder.lstrip("/"))
    return root
