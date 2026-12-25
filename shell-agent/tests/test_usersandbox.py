"""The sandbox for Kaggle. Needs root on Linux: sandbox/test_user_sandbox.sh runs these in a container."""

import os
import socket
import sys
import time
from pathlib import Path

import pytest

from shell_agent.sandbox import Limits
from shell_agent.usersandbox import UserSandbox
from test_sandbox import COUNT_FORKS

pytestmark = pytest.mark.skipif(sys.platform != "linux" or os.geteuid() != 0, reason="needs root on Linux")


def processes_of(uid):
    found = []
    for p in Path("/proc").glob("[0-9]*/status"):
        try:
            text = p.read_text()
        except OSError:
            continue
        if f"\nUid:\t{uid}\t" in text and "\nState:\tZ" not in text:
            found.append(p.parent.name)
    return found


def test_output_exit_code_and_user():
    with UserSandbox() as box:
        r = box.run("echo out; echo err >&2; exit 3")
        assert (r.exit_code, sorted(r.output.split()), r.timed_out) == (3, ["err", "out"], False)
        assert box.run("pwd; whoami; ls -ld ~ | cut -d' ' -f3").output.split() == ["/home/agent", "agent", "agent"]


def test_sockets_are_refused_and_counted():
    server = socket.create_server(("127.0.0.1", 0))
    with UserSandbox() as box:
        assert box.run("echo quiet").output == "quiet\n" and box.network_attempts() == 0
        r = box.run("echo > /dev/tcp/1.1.1.1/53")
        assert r.exit_code != 0 and "Network is unreachable" in r.output and box.network_attempts() == 1
        assert box.run(f"echo > /dev/tcp/127.0.0.1/{server.getsockname()[1]}").exit_code != 0
        other = "perl -MSocket -e 'socket(my $s, %s, SOCK_STREAM, 0) or print \"refused\"'"
        assert box.run(other % "PF_UNIX").output == box.run(other % "PF_INET6").output == "refused"


def test_no_privileges_and_no_way_out():
    Path("/root/host-secret").write_text("SECRET")
    with UserSandbox() as box:
        assert "SECRET" not in box.run("cat /root/host-secret /../root/host-secret").output
        assert box.run("chroot . /bin/true").exit_code != 0
        assert box.run("mknod x b 8 0").exit_code != 0
        assert box.run("echo x >> /etc/passwd").exit_code != 0
        assert box.run("su -c id </dev/null").exit_code != 0
        assert box.run(f"kill -0 {os.getpid()}").exit_code != 0
        writable = box.run("find / -writable ! -type l ! -path '/dev/*' 2>/dev/null").output.split()
        assert sorted(writable) == ["/home/agent", "/tmp"]


def test_memory_and_process_limits():
    with UserSandbox(Limits(processes=32)) as box:
        assert box.run("head -c 20M /dev/zero | tail | wc -c").output.strip() == str(20 * 1024 * 1024)
        assert box.run("set -o pipefail; head -c 600M /dev/zero | tail | wc -c").exit_code != 0
        assert 20 <= int(box.run(COUNT_FORKS).output) < 32


def test_timeout_ends_everything_but_keeps_the_files():
    with UserSandbox(Limits(seconds=1)) as box:
        start = time.monotonic()
        r = box.run("echo before > note; echo shown; sleep 60 & sleep 60")
        assert r.timed_out and r.exit_code is None and r.output == "shown\n" and time.monotonic() - start < 5
        assert "agent/note" in box.files() and box.network_attempts() is None
        with pytest.raises(RuntimeError, match="ran out of time"):
            box.run("echo again")


def test_fork_bomb_and_background_processes_are_ended():
    with UserSandbox(Limits(seconds=2)) as box:
        box.run(":(){ :|:& };:; sleep 30")
        with UserSandbox() as other:
            assert other.run("echo alive").output == "alive\n"
            other.run("setsid sleep 77 > /dev/null 2>&1 &")
            assert processes_of(other.uid)
    time.sleep(0.3)
    assert not processes_of(box.uid) and not processes_of(other.uid)


def test_total_disk_limit():
    with UserSandbox(Limits(home_mb=8)) as box:
        r = box.run("i=0; while true; do i=$((i+1)); head -c 1M /dev/zero > f$i; sleep 0.05; done")
        assert r.exit_code != 0 and not r.timed_out
        assert box.used("/home/agent") < 20 * 1024 * 1024


def test_files_cannot_lead_outside():
    Path("/root/host-secret").write_text("SECRET")
    with UserSandbox() as box:
        box.run("ln -s /root/host-secret link; mkfifo pipe; mkdir -m 000 hidden; echo a > a; ln a b")
        files = box.files()
        assert files["agent/link"][0] == files["agent/pipe"][0] == "other" and files["agent/hidden"][1] == 0
        assert files["agent/a"] == files["agent/b"] and files["agent/a"][0] == "file"
        assert box.files_containing("SECRET") == []
        assert sorted(box.files_containing("a\n")) == ["agent/a", "agent/b"]


def test_a_root_folder_is_emptied_before_it_is_used_again():
    with UserSandbox() as first:
        first.run("touch left /tmp/left; chmod 000 .")
        root = first.root
    with UserSandbox() as second:
        assert second.root == root and second.uid != first.uid
        assert second.files() == {"agent": ("folder", 0o755, "")} and list(second.files("/tmp")) == ["tmp"]
