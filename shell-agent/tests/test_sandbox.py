import json
import time

import pytest

from shell_agent.sandbox import Limits, Sandbox, docker

# Starts children that only sleep, and prints how many it got before fork failed.
COUNT_FORKS = """perl -e '
for my $n (0..299) {
    my $pid = fork;
    if (!defined $pid) { print $n; exit }
    if (!$pid) { close STDOUT; close STDERR; sleep 30; exit }
}
print "no limit"'"""


def exists(name):
    return bool(docker("ps", "--all", "--quiet", "--filter", f"name={name}").strip())


def test_output_and_exit_code():
    with Sandbox() as box:
        r = box.run("echo out; echo err >&2; exit 3")
        assert (r.exit_code, sorted(r.output.split()), r.timed_out, r.truncated) == (3, ["err", "out"], False, False)
        assert box.run("pwd; whoami").output.split() == ["/home/agent", "agent"]


def test_no_network():
    with Sandbox() as box:
        assert box.run("ls /sys/class/net").output.split() == ["lo"]
        r = box.run("echo > /dev/tcp/1.1.1.1/53")
        assert r.exit_code != 0 and "Network is unreachable" in r.output


def test_no_host_folders_and_no_privileges():
    with Sandbox() as box:
        info = json.loads(docker("inspect", box.name))[0]
        assert {m["Type"] for m in info["Mounts"]} == {"volume"} and not info["HostConfig"]["Privileged"]
        status = box.run("grep -E '^(CapEff|CapBnd|NoNewPrivs)' /proc/self/status").output.split()
        assert status == ["CapEff:", "0" * 16, "CapBnd:", "0" * 16, "NoNewPrivs:", "1"]
        assert box.run("echo x >> /etc/passwd").exit_code != 0


def test_memory_limit():
    with Sandbox(Limits(memory_mb=64)) as box:  # tail keeps input without a newline in memory
        assert box.run("head -c 20M /dev/zero | tail | wc -c").output.strip() == str(20 * 1024 * 1024)
        r = box.run("set -o pipefail; head -c 200M /dev/zero | tail | wc -c")
        assert r.exit_code == 137 and not r.timed_out
        assert box.run("echo alive").output == "alive\n"


def test_process_limit():
    with Sandbox(Limits(processes=32)) as box:
        assert 20 <= int(box.run(COUNT_FORKS).output) < 32


def test_fork_bomb_is_contained_and_removed():
    with Sandbox(Limits(seconds=3)) as box:
        box.run(":(){ :|:& };:; sleep 30")
        with Sandbox() as other:
            assert other.run("echo alive").output == "alive\n"
    assert not exists(box.name)


def test_timeout_stops_everything_but_keeps_the_files():
    with Sandbox(Limits(seconds=1)) as box:
        start = time.monotonic()
        r = box.run("echo before > note; echo shown; sleep 60 & sleep 60")
        assert r.timed_out and r.exit_code is None and r.output == "shown\n"
        assert time.monotonic() - start < 10
        assert docker("inspect", "--format", "{{.State.Paused}}", box.name).strip() == b"true"
        assert "agent/note" in box.files()
        with pytest.raises(RuntimeError, match="ran out of time"):
            box.run("echo again")


def test_output_is_cut():
    with Sandbox(Limits(seconds=1, output_bytes=1000)) as box:
        r = box.run("yes")
        assert r.timed_out and r.truncated and len(r.output) == 1000


def test_total_disk_limit():
    fill = "for i in $(seq 20); do head -c 1M /dev/zero > {0}/f$i || break; done 2>/dev/null; du -sm {0} | cut -f1"
    with Sandbox(Limits(home_mb=8, tmp_mb=4)) as box:  # many files, each of them small
        assert 7 <= int(box.run(fill.format("~")).output) <= 8
        assert 3 <= int(box.run(fill.format("/tmp")).output) <= 4
        assert box.run("rm ~/f*; echo room again > ~/note").exit_code == 0


def test_nowhere_else_to_write():
    with Sandbox() as box:
        writable = "find / -xdev -writable -type d 2>/dev/null; for m in $(cut -d' ' -f2 /proc/mounts); do "
        writable += "touch $m/probe 2>/dev/null && echo $m; done"
        assert set(box.run(writable).output.split()) <= {"/home/agent", "/tmp"}


def test_changes_are_seen():
    with Sandbox() as box:
        box.run("echo a > keep; echo b > edit; echo c > gone")
        before = box.files()
        box.run("echo B > edit; rm gone; mkdir -m 000 hidden; ln -s /etc/passwd link; touch /tmp/left")
        after = box.files()
        assert {p for p in before.keys() | after.keys() if before.get(p) != after.get(p)} == {
            "agent/edit", "agent/gone", "agent/hidden", "agent/link"}
        assert "tmp/left" in box.files("/tmp")


def test_each_sandbox_starts_clean_and_is_removed():
    with Sandbox() as first:
        first.run("touch left")
    with Sandbox() as second:
        assert "agent/left" not in second.files()
    assert not exists(first.name) and not exists(second.name)


def test_removed_when_the_attempt_raises():
    with pytest.raises(ZeroDivisionError):
        with Sandbox() as box:
            1 / 0
    assert not exists(box.name)
