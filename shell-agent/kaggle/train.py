"""The training trial on Kaggle. One notebook cell, GPU T4 x2, internet on, and the secret HF_TOKEN ticked.

Set PENALTY to rule, effects or none, and SPLIT to family or task. First a small run of a few minutes; the full one starts only if it works.
"""

import os
import subprocess
import sys
from pathlib import Path

REPO = "https://github.com/bhargaviHQ/huggingface-projects"
COMMIT = os.environ.get("COMMIT", "main")
PENALTY = os.environ.get("PENALTY", "rule")
SPLIT = os.environ.get("SPLIT", "family")
RESULTS_REPO = "bhargavis/shell-agent-runs"  # private; made by the first run. shell-agent-trial is public


def run(*args: str, **kwargs) -> None:
    print("$", *args, flush=True)
    subprocess.run(args, check=True, **kwargs)


def main() -> None:
    from kaggle_secrets import UserSecretsClient

    try:
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        sys.exit(f"tick HF_TOKEN under Add-ons > Secrets, then run again ({type(e).__name__})")
    repo = Path("/tmp/repo")
    if not repo.exists():
        run("git", "clone", "-q", "--filter=blob:none", REPO, str(repo))
        run("git", "-C", str(repo), "checkout", "-q", COMMIT)
    run("git", "-C", str(repo), "log", "-1", "--format=%H %s")
    project, trainer = repo / "shell-agent", repo / "duckdb-text2sql"
    env = {**os.environ, "HF_TOKEN": token, "SHELL_AGENT_SANDBOX": "user", "CUDA_VISIBLE_DEVICES": "0",
           "PYTHONPATH": f"{project / 'src'}:{trainer / 'src'}"}
    pip = [sys.executable, "-m", "pip"]
    run(*pip, "install", "-q", "-r", str(trainer / "requirements-train.txt"), "-e", str(trainer), "pytest", "pytest-xdist")
    subprocess.run([*pip, "uninstall", "-y", "-q", "torchao"])  # peft refuses Kaggle's old version
    subprocess.run([sys.executable, "-m", "text2sql.fastkernels"], cwd=trainer, env=env)  # without it: slower
    subprocess.run([*pip, "install", "-q", "flash-linear-attention"])
    run(sys.executable, "-m", "pytest", "-q", "-n", "3", "-p", "no:cacheprovider", "tests/test_usersandbox.py",
        "tests/test_all_tasks.py", cwd=project, env=env)
    trial = [sys.executable, "-m", "shell_agent.train", "--penalty", PENALTY, "--split", SPLIT, "--push", RESULTS_REPO]
    run(*trial, "--smoke", cwd=project, env=env)
    run(*trial, cwd=project, env=env)


if __name__ == "__main__":
    main()
