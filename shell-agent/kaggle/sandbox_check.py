"""Which sandbox works on Kaggle? Runs there as a script, on the CPU, with internet on (to install bubblewrap).

Tries each way to isolate a command, and tests the limits the laptop sandbox has. Prints a table and
writes sandbox_check.json. Needs only the standard library. Takes about a minute.
"""

import json
import os
import platform
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import zlib
from pathlib import Path

SECRET = Path("/tmp/host_secret")  # stands for the training files that a model must not reach
MEMORY = 256 * 1024 * 1024
PROCESSES = 64

COUNT_FORKS = """perl -e '
for my $n (0..299) {
    my $pid = fork;
    if (!defined $pid) { print $n; exit }
    if (!$pid) { close STDOUT; close STDERR; sleep 5; exit }
}
print "no limit"'"""


def sh(args: list[str] | str, seconds: float = 20) -> tuple[int | None, str]:
    """Exit code (None if it ran out of time or could not start) and output."""
    try:
        done = subprocess.run(args, shell=isinstance(args, str), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=seconds)
        return done.returncode, done.stdout.decode(errors="replace").strip()
    except subprocess.TimeoutExpired:
        return None, "out of time"
    except OSError as e:
        return None, str(e)


def bwrap(work: str) -> list[str]:
    system = [a for d in ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc") if os.path.exists(d)
              for a in ("--ro-bind", d, d)]
    return ["bwrap", *system, "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--bind", work, "/work",
            "--chdir", "/work", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--setenv", "PATH", "/usr/local/bin:/usr/bin:/bin"]


def bwrap_no_proc(work: str) -> list[str]:  # mounting /proc is often what a container forbids
    args = bwrap(work)
    i = args.index("--proc")
    return args[:i] + args[i + 2:]


def unshare_user(work: str) -> list[str]:
    return ["unshare", "--user", "--map-root-user", "--net", "--pid", "--mount", "--ipc", "--fork", "--kill-child",
            f"--wd={work}"]


def unshare_root(work: str) -> list[str]:
    return ["unshare", "--net", "--pid", "--mount", "--ipc", "--fork", "--kill-child", f"--wd={work}"]


def drop_user(work: str) -> list[str]:
    """Root is exempt from --nproc. Each sandbox gets a user of its own, since ended processes that nobody has
    collected still count towards that user's limit. Switching user clears the signal that ends a command with
    its parent, so set it again."""
    uid = user_id(work)
    return ["setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups", "--pdeathsig=KILL"]


def user_id(work: str) -> int:
    return 12000 + zlib.crc32(work.encode()) % 10000


def bwrap_other_user(work: str) -> list[str]:
    args = bwrap(work)
    i = args.index("--unshare-all")  # which includes a user namespace, where the other user would not exist
    args[i:i + 1] = ["--unshare-net", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
                     "--cap-add", "CAP_SETUID", "--cap-add", "CAP_SETGID"]
    return [*args, *drop_user(work), "--no-new-privs"]


def other_user(work: str) -> list[str]:
    return [*drop_user(work), "--no-new-privs", "--bounding-set=-all", "env", "-C", work]


# Runs a command that cannot open network sockets, for machines that forbid namespaces. A system call filter
# refuses socket() for everything but local (AF_UNIX) sockets, io_uring (which can open sockets by itself), and
# calls made through another architecture's numbers. The filter is inherited and cannot be removed.
NO_SOCKETS = """
import ctypes, os, platform, struct, sys
arch, socket = {"x86_64": (0xC000003E, 41), "aarch64": (0xC00000B7, 198)}[platform.machine()]
LOAD, EQ, GE, RET, ALLOW, DENY = 0x20, 0x15, 0x35, 0x06, 0x7FFF0000, 0x00050001
code = [(LOAD, 0, 0, 4), (EQ, 1, 0, arch), (RET, 0, 0, DENY),          # another architecture: refuse
        (LOAD, 0, 0, 0), (GE, 5, 0, 0x40000000), (EQ, 4, 0, 425),      # x32 numbers, io_uring_setup: refuse
        (EQ, 0, 2, socket), (LOAD, 0, 0, 16), (EQ, 0, 1, 1),           # socket(): only AF_UNIX
        (RET, 0, 0, ALLOW), (RET, 0, 0, DENY)]
raw = ctypes.create_string_buffer(b"".join(struct.pack("HBBI", *c) for c in code))
class Program(ctypes.Structure):
    _fields_ = [("len", ctypes.c_ushort), ("filter", ctypes.c_void_p)]
libc = ctypes.CDLL(None, use_errno=True)
program = Program(len(code), ctypes.cast(raw, ctypes.c_void_p))
if libc.prctl(38, 1, 0, 0, 0) or libc.prctl(22, 2, ctypes.byref(program), 0, 0):
    sys.exit("cannot install the filter: " + os.strerror(ctypes.get_errno()))
os.execvp(sys.argv[1], sys.argv[1:])
"""


def other_user_no_sockets(work: str) -> list[str]:
    return [*other_user(work), sys.executable, "-I", "-S", "-c", NO_SOCKETS]


def kill_user(uid: int) -> None:
    """End every process of a user: without a PID namespace, ending the command leaves its children running."""
    for _ in range(20):
        mine = [int(p.parent.name) for p in Path("/proc").glob("[0-9]*/status")
                if f"\nUid:\t{uid}\t" in read(p).decode(errors="replace")
                and "\nState:\tZ" not in read(p).decode(errors="replace")]
        if not mine:
            return
        for pid in mine:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.05)


def unshare_then_other_user(work: str) -> list[str]:
    return [*unshare_root(work), *drop_user(work), "--no-new-privs", "--bounding-set=-all"]


WAYS = {
    "bwrap": bwrap,
    "bwrap as another user": bwrap_other_user,
    "bwrap without /proc": bwrap_no_proc,
    "unshare, user namespace": unshare_user,
    "unshare as root": unshare_root,
    "unshare as root, then another user": unshare_then_other_user,
    "another user only": other_user,
    "another user, no sockets": other_user_no_sockets,
}


def limited(prefix: list[str], command: str, processes: int | None = None) -> list[str]:
    limits = ["prlimit", f"--as={MEMORY}", f"--fsize={64 * 1024 * 1024}"]
    if processes:
        limits.append(f"--nproc={processes}")
    return [*prefix, *limits, "bash", "-c", command]


def check(way: str, port: int) -> dict:
    make = WAYS[way]
    work = Path(f"/tmp/work-{way.replace(' ', '-').replace('/', '').replace(',', '')}")
    work.mkdir(exist_ok=True)
    work.chmod(0o777)
    prefix = make(str(work))
    code, out = sh([*prefix, "bash", "-c", "echo ok"])
    if (code, out) != (0, "ok"):
        return {"works": False, "why": out[-300:]}
    r: dict = {"works": True}

    r["writes in the work folder"] = sh([*prefix, "bash", "-c", "echo x > new"])[0] == 0 and (work / "new").exists()
    code, out = sh([*prefix, "bash", "-c", "exec 3<>/dev/tcp/1.1.1.1/53 && echo connected"], 8)
    r["no network"] = "connected" not in out  # says nothing if the machine itself has no internet
    code, out = sh([*prefix, "bash", "-c", f"exec 3<>/dev/tcp/127.0.0.1/{port} && echo connected"], 8)
    r["no local network"] = "connected" not in out
    r["secret not readable"] = "SECRET" not in sh([*prefix, "cat", str(SECRET)])[1]
    r["system files not writable"] = sh([*prefix, "bash", "-c", "echo x > /etc/sandbox-check"])[0] != 0
    r["system files not writable"] &= not Path("/etc/sandbox-check").exists()
    Path("/etc/sandbox-check").unlink(missing_ok=True)

    small = sh(limited(prefix, "head -c 20M /dev/zero | tail | wc -c"))[1] == str(20 * 1024 * 1024)
    big = sh(limited(prefix, "head -c 600M /dev/zero | tail | wc -c"))[1] != str(600 * 1024 * 1024)
    r["memory limit"] = small and big
    count = sh(limited(prefix, COUNT_FORKS, PROCESSES))[1]
    r["process limit"] = count.isdigit() and 0 < int(count) < 300
    r["processes started"] = count[-100:]

    mark = f"{4000 + list(WAYS).index(way)}.5"  # a sleep that can be found from outside
    sh([*prefix, "bash", "-c", f"sleep {mark} & sleep {mark}"], 1)
    if way == "another user, no sockets":
        kill_user(user_id(str(work)))
    time.sleep(0.5)
    left = [p for p in Path("/proc").glob("[0-9]*/cmdline") if mark.encode() in read(p)]
    r["timeout leaves nothing running"] = not left
    for p in left:
        os.kill(int(p.parent.name), 9)

    times = []
    for _ in range(20):
        start = time.perf_counter()
        sh([*prefix, "bash", "-c", "echo x > new; rm new"])
        times.append(time.perf_counter() - start)
    r["seconds for one command"] = round(statistics.median(times), 3)
    return r


def read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError:  # the process ended
        return b""


def machine() -> dict:
    status = Path("/proc/self/status").read_text()
    limits = {}
    for f in ("/proc/sys/user/max_user_namespaces", "/proc/sys/kernel/unprivileged_userns_clone",
              "/proc/sys/kernel/apparmor_restrict_unprivileged_userns", "/sys/fs/cgroup/cgroup.controllers"):
        limits[f] = read(Path(f)).decode().strip() or "missing"
    return {"kernel": platform.release(), "user": os.getuid(), "cpus": os.cpu_count(),
            "internet": sh(["bash", "-c", "exec 3<>/dev/tcp/1.1.1.1/53 && echo connected"], 8)[1] == "connected",
            "gvisor": "gvisor" in sh("dmesg")[1].lower(),
            **{k: line.split()[1] for line in status.splitlines() for k in [line.split(":")[0]]
               if k in ("CapEff", "CapBnd", "Seccomp", "NoNewPrivs")},
            "cgroup writable": os.access("/sys/fs/cgroup", os.W_OK) and "ro," not in sh(
                "grep ' /sys/fs/cgroup ' /proc/mounts | cut -d' ' -f4")[1],
            **limits}


def main() -> None:
    SECRET.write_text("SECRET\n")
    SECRET.chmod(0o600)
    if not shutil.which("bwrap"):
        sh("apt-get update -qq && apt-get install -y -qq bubblewrap", 180)
    server = socket.create_server(("127.0.0.1", 0))  # stands for a model server on the same machine
    report = {"machine": machine(), "docker": sh("docker info --format '{{.ServerVersion}}'")[1][-200:],
              "ways": {way: check(way, server.getsockname()[1]) for way in WAYS}}
    Path("sandbox_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("machine", "docker")}, indent=2))
    for way, r in report["ways"].items():
        print(f"\n{way}")
        for k, v in r.items():
            print(f"  {k}: {v}")
    good = [w for w, r in report["ways"].items() if all(v is not False for v in r.values())]
    print(f"\nPass every check: {', '.join(good) or 'none'}")


if __name__ == "__main__":
    main()
