"""Which sandbox works on Kaggle? Runs there as a script, on the CPU, with internet on (to install bubblewrap).

Tries each way to isolate a command, and tests the limits the laptop sandbox has. Prints a table and
writes sandbox_check.json. Needs only the standard library. Takes about a minute.
"""

import json
import os
import platform
import shutil
import statistics
import subprocess
import time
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


# Root is exempt from --nproc. Switching user clears the signal that ends a command with its parent, so set it again.
DROP_USER = ["setpriv", "--reuid=12345", "--regid=12345", "--clear-groups", "--pdeathsig=KILL"]


def bwrap_other_user(work: str) -> list[str]:
    args = bwrap(work)
    i = args.index("--unshare-all")  # which includes a user namespace, where the other user would not exist
    args[i:i + 1] = ["--unshare-net", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
                     "--cap-add", "CAP_SETUID", "--cap-add", "CAP_SETGID"]
    return [*args, *DROP_USER, "--no-new-privs"]


def other_user(work: str) -> list[str]:
    return [*DROP_USER, "--no-new-privs", "--bounding-set=-all", "env", "-C", work]


def unshare_then_other_user(work: str) -> list[str]:
    return [*unshare_root(work), *DROP_USER, "--no-new-privs", "--bounding-set=-all"]


WAYS = {
    "bwrap": bwrap,
    "bwrap as another user": bwrap_other_user,
    "bwrap without /proc": bwrap_no_proc,
    "unshare, user namespace": unshare_user,
    "unshare as root": unshare_root,
    "unshare as root, then another user": unshare_then_other_user,
    "another user only": other_user,
}


def limited(prefix: list[str], command: str, processes: int | None = None) -> list[str]:
    limits = ["prlimit", f"--as={MEMORY}", f"--fsize={64 * 1024 * 1024}"]
    if processes:
        limits.append(f"--nproc={processes}")
    return [*prefix, *limits, "bash", "-c", command]


def check(way: str) -> dict:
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
    r["no network"] = "connected" not in out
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
    report = {"machine": machine(), "docker": sh("docker info --format '{{.ServerVersion}}'")[1][-200:],
              "ways": {way: check(way) for way in WAYS}}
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
