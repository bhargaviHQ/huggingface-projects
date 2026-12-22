"""Hugging Face Space: convert a SQLite query to DuckDB, explain each change and, given the database,
check that both return the same rows. The logic is in sqlite_to_duckdb.demo."""

import tempfile
from pathlib import Path

import gradio as gr

from sqlite_to_duckdb import demo
from sqlite_to_duckdb.verify import MAX_BYTES

EXAMPLE_DB = demo.example_db(Path(tempfile.mkdtemp()) / "example.sqlite")


def run(sql: str, schema: str, upload: str | None, use_example: bool):
    db = Path(upload) if upload else (EXAMPLE_DB if use_example else None)
    a = demo.answer(sql, schema, db)
    show = bool(a.verdict) and not a.error
    return (a.duckdb_sql, demo.markdown(a),
            gr.update(value=a.sqlite_rows or None, visible=show),
            gr.update(value=a.duckdb_rows or None, visible=show))


def pick_example(label: str):
    sql = dict(demo.EXAMPLES)[label]
    return sql, demo.EXAMPLE_SCHEMA, True


# uploaded files are removed from Gradio's cache after 10 minutes; answer() deletes its DuckDB copy at once
with gr.Blocks(title="SQLite to DuckDB", delete_cache=(600, 600)) as app:
    gr.Markdown(
        "# SQLite to DuckDB\n"
        "Paste a SQLite query and get the DuckDB version, with the reason for every change beyond syntax. "
        "Add the schema (`CREATE TABLE` statements) for the changes that need column types, or upload the "
        f"SQLite database (up to {MAX_BYTES // 2**20} MB) to run both queries and compare the rows. "
        "Queries run read-only with a 10 second limit; uploads are not kept.\n\n"
        "On every Spider and BIRD query it returns the same rows for 88% to 93% of them, and is clearly "
        "wrong for about 2%. What it gets wrong, and the code: "
        "[github.com/bhargaviHQ/huggingface-projects](https://github.com/bhargaviHQ/huggingface-projects/tree/main/sqlite-to-duckdb)"
    )
    with gr.Row():
        with gr.Column():
            sql = gr.Code(label="SQLite query", language="sql", lines=6)
            example = gr.Dropdown([label for label, _ in demo.EXAMPLES], label="Examples", value=None)
            with gr.Accordion("Schema (optional)", open=False):
                schema = gr.Code(label="CREATE TABLE statements", language="sql", lines=6)
            upload = gr.File(label="SQLite database (optional)", type="filepath",
                             file_types=[".sqlite", ".sqlite3", ".db"])
            use_example = gr.Checkbox(label="Use the example database (for the examples)", value=False)
            go = gr.Button("Convert", variant="primary")
        with gr.Column():
            duck = gr.Code(label="DuckDB query", language="sql", interactive=False)
            notes = gr.Markdown()
    with gr.Row():
        sqlite_rows = gr.Dataframe(label=f"SQLite (first {demo.PREVIEW_ROWS} rows)", visible=False, wrap=True)
        duckdb_rows = gr.Dataframe(label=f"DuckDB (first {demo.PREVIEW_ROWS} rows)", visible=False, wrap=True)

    example.change(pick_example, example, [sql, schema, use_example])
    go.click(run, [sql, schema, upload, use_example], [duck, notes, sqlite_rows, duckdb_rows])

if __name__ == "__main__":
    app.queue(default_concurrency_limit=2).launch()
