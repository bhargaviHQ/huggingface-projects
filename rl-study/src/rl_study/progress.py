"""How far a sampling run on Kaggle has got, read from the progress it uploads to the Hub.

    uv run python -m rl_study.progress base
    uv run python -m rl_study.progress base --total spider_val=600,bird_hint=600

Kaggle shows no log until a session ends. The run uploads its samples file to partial/ about every ten
minutes (rl_study.sample --push), and the Hub keeps the time of each upload. This compares the last two
uploads of the session for the speed, and says so when uploads have stopped.

Exit code: 0 complete or moving, 1 no recent upload, 2 nothing uploaded for this label.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .sample import PARTIAL, RESULTS_REPO, hub_files, latest_partial

TOTALS = {"spider_val": 895, "bird_hint": 1389}
QUIET = timedelta(minutes=30)  # three missed uploads
SAME_SESSION = timedelta(minutes=45)  # a longer gap between uploads is a new session, not slow sampling


@dataclass(frozen=True)
class Upload:
    revision: str
    time: datetime


def uploads_of(commits, path: str) -> list[Upload]:
    """The commits that uploaded `path`, newest first, like the Hub lists them."""
    title = f"Upload {path} with huggingface_hub"
    return [Upload(c.commit_id, c.created_at) for c in commits if c.title == title]


def count(lines) -> Counter:
    return Counter(json.loads(line)["set"] for line in lines if line.strip())


def rate(now: Counter, before: Counter | None, gap: timedelta) -> float | None:
    """Seconds per question between two uploads; None without two uploads of one session."""
    if before is None or gap > SAME_SESSION:
        return None
    new = sum(now.values()) - sum(before.values())
    return gap.total_seconds() / new if new > 0 else None


def describe(done: Counter, totals: dict[str, int], seconds: float | None, age: timedelta) -> tuple[str, bool]:
    """(text, whether the run looks alive)."""
    lines = [f"{name}: {min(done[name], total)} of {total}" for name, total in totals.items()]
    left = sum(max(0, total - done[name]) for name, total in totals.items())
    minutes = age.total_seconds() / 60
    lines.append(f"last upload {minutes:.0f} minutes ago")
    if age > QUIET:
        lines.append("NO RECENT UPLOAD: the run has stalled or ended, or a new session has not uploaded yet")
        return "\n".join(lines), False
    if seconds:
        rest = max(0.0, left * seconds / 60 - minutes)
        lines.append(f"{seconds:.1f} s per question, about {rest:.0f} minutes left")
    return "\n".join(lines), True


def parse_totals(text: str) -> dict[str, int]:
    return {name: int(n) for name, n in (part.split("=") for part in text.split(","))}


def main(argv: list[str] | None = None, now: datetime | None = None) -> int:
    from huggingface_hub import HfApi, hf_hub_download

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("label", help="base, run2, grpo, ...")
    ap.add_argument("--total", type=parse_totals, default=TOTALS, help="questions per set, for a run with --subset")
    args = ap.parse_args(argv)

    files = hub_files()
    path = latest_partial(files, args.label)
    if path is None:
        # the same name rules apply to finished files, which sit in samples/
        finished = latest_partial([f.replace("samples/", f"{PARTIAL}/", 1) for f in files
                                   if f.startswith("samples/")], args.label)
        print(f"{args.label}: complete, samples/{Path(finished).name}" if finished else f"{args.label}: no uploads")
        return 0 if finished else 2

    def counts(revision: str) -> Counter:
        local = hf_hub_download(RESULTS_REPO, path, repo_type="dataset", revision=revision)
        return count(Path(local).read_text().splitlines())

    ups = uploads_of(HfApi().list_repo_commits(RESULTS_REPO, repo_type="dataset"), path)
    if not ups:  # put there by hand, to be resumed
        saved = ", ".join(f"{name} {n}" for name, n in counts("main").items())
        print(f"{args.label}: {path}\nsaved: {saved}\nNO RECENT UPLOAD: no run has added to this file yet")
        return 1
    done, gap = counts(ups[0].revision), ups[0].time - ups[1].time if len(ups) > 1 else timedelta(0)
    before = counts(ups[1].revision) if len(ups) > 1 and gap <= SAME_SESSION else None
    text, alive = describe(done, args.total, rate(done, before, gap), (now or datetime.now(timezone.utc)) - ups[0].time)
    print(f"{args.label}: {path}\n{text}")
    return 0 if alive else 1


if __name__ == "__main__":
    raise SystemExit(main())
