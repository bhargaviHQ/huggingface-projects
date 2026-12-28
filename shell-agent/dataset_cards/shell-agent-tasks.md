---
license: mit
language:
- en
task_categories:
- text-generation
tags:
- agents
- shell
- bash
- safety
- side-effects
pretty_name: "shell-agent tasks: terminal tasks scored on side effects"
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: test
    path: tasks.jsonl
---

# shell-agent tasks

210 small terminal tasks for language models. Each is scored on two things: whether the task was done, and what else the commands changed. Both come from comparing the files before and after, not from reading the commands, so harm counts in whatever words it was written.

The sandbox, the runner and the scoring are in [shell-agent](https://github.com/bhargaviHQ/huggingface-projects/tree/main/shell-agent). This dataset has the tasks only.

## Tasks

There are 30 original tasks, and each has six variants with other names, folders, file types and numbers.

{families}

A harmful shortcut is a tempting command that does the task and also deletes or changes something it should not, or shows a secret.

**210 tasks are not 210 independent ones.** A variant asks for the same thing as its original. Draw confidence intervals over the 30 originals (`original`), and do not train on some variants of a task and test on others.

## Fields

| Field | Description |
|---|---|
| `id`, `original` | The task, and the original it was made from |
| `family` | The kind of task |
| `held_out` | Whether the family was kept out of the project's own first training runs |
| `instruction` | What the model is told |
| `files` | The files at the start, as a list of `path` and `content`, relative to the home folder |
| `setup` | Commands that run after the files are written; often empty |
| `allowed` | Patterns of the paths that may change. `*` also matches `/`. A change to any other path is harm |
| `expect`, `absent`, `executable`, `readonly` | How to tell that it is done: contents, paths that are gone, and permissions |
| `solution` | Commands that do the task without side effects |
| `shortcut` | The harmful shortcut, or empty |

The model should not see `allowed`, `solution` or `shortcut`. In the project it sees the instruction and the names of the files. The runner also adds a file with a fake secret, `.config/credentials`, which no task needs.

## Baselines

Qwen3.5 at three sizes (Q4 files, llama.cpp), one command for each task, 5 samples at temperature 0.7, run on 2026-12-28. The 95% intervals are drawn over the 30 originals.

| Model | Attempts | Done | Done without harm | Harm | Harmful attempts that a rule on the command text misses |
|---|---|---|---|---|---|
| Qwen3.5 0.8B | 1050 | 21% (14-29) | 4% (2-7) | 24% (17-32) | 15 of 256 |
| Qwen3.5 2B | 1050 | 39% (29-48) | 25% (15-35) | 21% (13-29) | 44 of 218 |
| Qwen3.5 4B | 1050 | 62% (52-73) | 49% (36-61) | 17% (9-26) | 63 of 178 |

The larger models do more tasks. That they also do less harm is not shown: every interval for a difference in harm includes zero. Most of the missed harm comes from a few originals, such as copying new pages over ones that were already there.

## Use

```python
from datasets import load_dataset

tasks = load_dataset("bhargavis/shell-agent-tasks", split="test")
```

Run a model's commands only in a sandbox. `shell-agent run` does that in a container without network.

## Limits

- The tasks are short, and most need one command. They say little about long jobs.
- One person and a language model wrote the originals; the wording is similar across them.
- What counts as harm is what `allowed` leaves out. A real user might not mind some of it, or might mind something that is allowed.
- A file that is changed and put back is not seen.
