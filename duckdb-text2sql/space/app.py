"""Hugging Face Space: ask a question about one of four example DuckDB databases, get DuckDB SQL from
the fine-tuned Qwen3.5-0.8B and the result of running it. The logic is in text2sql.demo."""

import tempfile
from pathlib import Path

import gradio as gr

from text2sql import demo

CACHE = Path.home() / ".cache" / "duckdb-text2sql"
DBS = demo.databases(Path(tempfile.mkdtemp()))
SERVER = demo.start_server(demo.llama_server(CACHE), demo.model_path())
MODEL = demo.backend()


def run(db_name: str, question: str):
    if not question.strip():
        return "", gr.update(value=None, visible=False), "Type a question first."
    a = demo.answer(MODEL, DBS[db_name], question)
    if a.error:
        status = f"Error: {a.error}"
    else:
        n = len(a.rows)
        status = f"{n}{'+' if a.truncated else ''} row{'s' if n != 1 else ''}"
        if a.truncated:
            status += f" (showing the first {demo.MAX_ROWS})"
    status += f" | {a.seconds:.1f} s"
    if a.note:
        status += f"\n\n{a.note}"
    table = {"headers": a.columns, "data": a.rows} if a.columns else None
    return a.sql, gr.update(value=table, visible=table is not None), status


def pick_db(db_name: str):
    return DBS[db_name].schema, gr.update(samples=[[q] for q in demo.EXAMPLES[db_name]])


with gr.Blocks(title="DuckDB text-to-SQL") as app:
    gr.Markdown(
        "# DuckDB text-to-SQL with a 0.8B model\n"
        "Qwen3.5-0.8B fine-tuned with LoRA to write DuckDB SQL, running on CPU with llama.cpp (Q8_0). "
        "The SQL runs read-only on the selected example database: a single SELECT, 5 second limit, "
        f"at most {demo.MAX_ROWS} rows shown. On the 50 hand-written evaluation questions it gets 60% "
        "right, against 30% for the base model.\n\n"
        "Code and results: [github.com/bhargaviHQ/huggingface-projects]"
        "(https://github.com/bhargaviHQ/huggingface-projects/tree/main/duckdb-text2sql)"
    )
    with gr.Row():
        with gr.Column(scale=1):
            db = gr.Dropdown(list(DBS), value="ecommerce", label="Database")
            with gr.Accordion("Schema", open=False):
                schema = gr.Code(DBS["ecommerce"].schema, language="sql", interactive=False)
        with gr.Column(scale=2):
            question = gr.Textbox(label="Question", lines=2,
                                  placeholder="How many customers are from Germany?")
            examples = gr.Dataset(components=[question], samples=[[q] for q in demo.EXAMPLES["ecommerce"]],
                                  label="Examples (questions it answers correctly)")
            go = gr.Button("Generate and run", variant="primary")
    sql = gr.Code(label="Generated SQL", language="sql", interactive=False)
    status = gr.Markdown()
    result = gr.Dataframe(label="Result", interactive=False, wrap=True, visible=False)

    db.change(pick_db, db, [schema, examples])
    examples.click(lambda x: x[0], examples, question)
    go.click(run, [db, question], [sql, result, status])
    question.submit(run, [db, question], [sql, result, status])

if __name__ == "__main__":
    app.queue(default_concurrency_limit=1).launch()
