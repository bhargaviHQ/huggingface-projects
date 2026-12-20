"""The logic behind the Hugging Face Space (space/app.py), kept in the package so it is tested.

The Space runs the GGUF model with llama.cpp's llama-server on CPU, the way the GGUF results in the
README were measured, and runs the generated SQL in the same sandbox as the RL reward: read-only,
exactly one SELECT statement, no file or network access, a time limit and a row cap.

Run it locally (Metal crashes on macOS 13, so the server runs on CPU there as well):

    LLAMA_SERVER=~/tools/llama.cpp/build/bin/llama-server \\
    MODEL_PATH=~/models/Qwen3.5-0.8B-text2sql-run2-Q8_0.gguf \\
    uv run --with gradio==6.33.0 python space/app.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import os
import subprocess
import tarfile
import time
import urllib.request
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from .compare import UnsafeQuery, query_table
from .models import OpenAICompatBackend
from .prompt import extract_sql
from .resample import SAMPLING, resample, retry_note
from .schemas import build_all, schema_ddl

MODEL_REPO = "bhargavis/duckdb-text2sql-qwen3.5-0.8b-gguf"
MODEL_FILE = "duckdb-text2sql-qwen3.5-0.8b-run2-Q8_0.gguf"

# llama.cpp release used on the Space (Linux x64, CPU). The README results came from a local build
# 15 commits older, the closest release build after it.
LLAMA_CPP_BUILD = "b12839"
LLAMA_CPP_URL = (f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_BUILD}/"
                 f"llama-{LLAMA_CPP_BUILD}-bin-ubuntu-x64.tar.gz")
LLAMA_CPP_SHA256 = "96a623014e5c76f3e75b0527debcc054cfdeffaed0e64f88bf77745af3a66e8d"

# Same settings as scripts/run_baseline.sh: thinking off, 8k context, CPU only.
SERVER_ARGS = ["-c", "8192", "--jinja", "--reasoning", "off", "-ngl", "0", "--device", "none"]

MAX_ROWS = 100
TIMEOUT_S = 5.0
MAX_NEW_TOKENS = 256
RESAMPLES = 5  # queries sampled when the first one fails or returns nothing
VOTE_ROWS = 10_000  # rows compared between samples, as in sql-repair

# Questions from evals/baseline_v0.jsonl that run 2 (Q8_0) answers correctly.
EXAMPLES = {
    "ecommerce": [
        "How many orders are there for each order status? Return the status and the count.",
        "Which customers have never placed an order? Return their names.",
        "How many customers placed their first ever order in 2025?",
    ],
    "flights": [
        "What is the average departure delay in minutes for each airline, excluding cancelled flights? "
        "Return the airline name and the average delay.",
        "How many flights had a departure delay of more than 60 minutes in each month of 2025? "
        "Return the month number and the count, ordered by month.",
        "Which city has the most scheduled departing flights? Return the city name.",
    ],
    "hr": [
        "What is the average salary in each department? Return the department name and average salary.",
        "List the 3 highest paid employees in each department (exactly 3 per department, or fewer if "
        "the department is smaller; break salary ties by employee name alphabetically). "
        "Return department name, employee name and salary.",
    ],
    "web": [
        "How many users have 'ai' among their interests?",
        "For each user who has sessions, what device did they use in their earliest session? "
        "Return user id and device.",
        "For each interest, how many users have that interest? Return the interest and the user count.",
    ],
}


@dataclass
class Database:
    path: Path
    schema: str


def databases(out_dir: Path) -> dict[str, Database]:
    """Build the four evaluation databases (seeded, so identical to the ones in the results)."""
    return {name: Database(path, schema_ddl(path)) for name, path in build_all(out_dir).items()}


def llama_server(cache_dir: Path) -> Path:
    """Path to llama-server: $LLAMA_SERVER if set, else the pinned release, downloaded once."""
    if os.environ.get("LLAMA_SERVER"):
        return Path(os.environ["LLAMA_SERVER"]).expanduser()
    binary = cache_dir / f"llama-{LLAMA_CPP_BUILD}" / "llama-server"
    if binary.exists():
        return binary
    cache_dir.mkdir(parents=True, exist_ok=True)
    archive = cache_dir / "llama.tar.gz"
    urllib.request.urlretrieve(LLAMA_CPP_URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != LLAMA_CPP_SHA256:
        archive.unlink()
        raise RuntimeError(f"llama.cpp download has sha256 {digest}, expected {LLAMA_CPP_SHA256}")
    with tarfile.open(archive) as tar:
        tar.extractall(cache_dir, filter="data")
    archive.unlink()
    binary.chmod(0o755)  # the "data" filter drops the executable bit
    return binary


def model_path() -> Path:
    """The GGUF file: $MODEL_PATH if set, else downloaded from the Hub (HF_TOKEN is used if the
    repo is private)."""
    if os.environ.get("MODEL_PATH"):
        return Path(os.environ["MODEL_PATH"]).expanduser()
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(MODEL_REPO, MODEL_FILE))


def start_server(binary: Path, model: Path, port: int = 8080, wait_s: float = 300.0) -> subprocess.Popen:
    """Start llama-server and wait until it answers /health."""
    proc = subprocess.Popen([str(binary), "-m", str(model), "--host", "127.0.0.1", "--port", str(port),
                             *SERVER_ARGS])
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2):
                return proc
        except OSError:
            time.sleep(1)
    proc.terminate()
    raise RuntimeError(f"llama-server did not become ready within {wait_s:.0f}s")


def backend(port: int = 8080) -> OpenAICompatBackend:
    return OpenAICompatBackend("model", f"http://127.0.0.1:{port}/v1", max_tokens=MAX_NEW_TOKENS, timeout_s=120)


@dataclass
class Answer:
    sql: str
    columns: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    error: str = ""
    note: str = ""  # set when the first query failed or returned nothing
    truncated: bool = False
    seconds: float = 0.0


def _cell(v) -> str | int | float | None:
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, dt.datetime):
        return v.isoformat(sep=" ")
    if isinstance(v, (dt.date, dt.time)):
        return v.isoformat()
    return str(v)  # lists, structs, maps


def _error(e: Exception) -> str:
    if isinstance(e, UnsafeQuery):
        return "Not run: the demo only runs a single SELECT query."
    return str(e).splitlines()[0] if str(e) else type(e).__name__


def answer(model, db: Database, question: str) -> Answer:
    """Generate SQL for the question and run it in the sandbox. If it fails or returns no rows, answer
    with the result most of up to RESAMPLES sampled queries agree on."""
    start = time.monotonic()
    out = Answer(sql=extract_sql(model.generate(db.schema, question, "")))
    columns, rows = [], []
    try:
        columns, rows = query_table(db.path, out.sql, timeout_s=TIMEOUT_S, sandbox=True, max_rows=MAX_ROWS + 1)
    except Exception as e:  # noqa: BLE001  any DuckDB error is shown to the user
        out.error = _error(e)
    if not rows:
        best = resample(
            lambda i: extract_sql(model.generate(db.schema, question, "", sampling={**SAMPLING, "seed": i + 1})),
            # one thread, so a result cut at VOTE_ROWS keeps the same rows every time
            lambda sql: query_table(db.path, sql, timeout_s=TIMEOUT_S, threads=1, sandbox=True, max_rows=VOTE_ROWS),
            RESAMPLES)
        out.note = retry_note(f"failed ({out.error})" if out.error else "returned no rows", best, RESAMPLES)
        if best:
            out.sql, (columns, rows), out.error = best.sql, best.result, ""
    out.columns = columns
    out.truncated = len(rows) > MAX_ROWS
    out.rows = [[_cell(v) for v in r] for r in rows[:MAX_ROWS]]
    out.seconds = time.monotonic() - start
    return out
