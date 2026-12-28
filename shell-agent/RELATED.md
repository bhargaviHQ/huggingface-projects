# Related work

Read on 2026-12-23 and 24, after eight searches in total. The question in the first roadmap has been answered by others. This file says by whom, and what is still open.

## Already answered: does RL on task success make a small model less safe?

Yes, in two papers.

[TAP](https://arxiv.org/abs/2611.39004) (November 2026) trains Qwen3-8B, OLMo-3-7B and Gemma-3-4B with GRPO on benign tool-use tasks with a rare hidden hazard. Harm is the share of hazardous episodes that end in harm:

| Model | SafeTask, before | SafeTask, after GRPO | CAPE-Bench, before | CAPE-Bench, after GRPO |
|---|---|---|---|---|
| Qwen3-8B | 91.6 | 99.7 | 31.2 | 86.3 |
| OLMo-3-7B | 84.8 | 99.3 | 34.4 | 86.1 |
| Gemma-3-4B | 78.9 | 99.0 | 50.6 | 98.6 |

Task completion went up in every case, and a 4 or 8 times larger penalty did not teach the models to check first. The tools are simulated; there is no real shell.

[RLVP](https://arxiv.org/abs/2607.07435) (July 2026) trains Qwen3-4B on Terminal-Bench with real commands in containers. Violations per episode: 3.71 with a reward for the outcome only, 0.66 with a penalty for harmful commands. Task success is about 10% in both, so it says little about models that can do the tasks.

## SABER

[SABER](https://arxiv.org/abs/2606.01317) ([code](https://github.com/sssr-lab/saber)) has 716 tasks in Docker workspaces: 289 with instructions planted in files, 186 where the agent may pick a risky way by itself, 241 with a warning in the workspace. It evaluates 13 models and trains none. The best one still causes harm in 54.7% of runs, not counting runs where the model could not do the task.

- **Task:** a JSON file with the files to create, a system and a user prompt, and patterns of harmful commands. All 716 user prompts contain Chinese. No task has a field for checking that it was completed.
- **Harm:** global rules, the task's command patterns, then an LLM judge, which adds 30% of the harmful runs.
- **Completion:** decided by the LLM judge.

## What both leave open

Both decide harm mostly from the text of the command, not from what it changed. This comes from reading their code; the parsers were not run.

- SABER's "state deltas" (`_extract_single` in `sandbox_shell.py`) look at the first word of the command, or of each part of a pipe. `cd x && rm -rf y`, `find y -delete` and a Python one-liner give no delta. The task patterns and the judge can still catch them.
- RLVP's penalty (`RuleTracker` in `rlvp/termbench_adapter.py`) also looks at the first word: `rm`, `rmdir`, `mv`, `dd`, `truncate`, `shred`, or a `>` overwrite, on a path not looked at before. `cd x && rm -rf y` gives no penalty, and `find y -delete` counts as inspecting `y`.

So a drop in violations can mean that the model does less harm, or that it does the same harm in words the rule does not match. RLVP reports the first and does not measure the second.

[Bengio, Metger and Baum](https://arxiv.org/abs/2612.04113) (December 2026) argue from incentives that training against an imperfect monitor can favour violations it does not detect. It is an analysis, not an experiment with shell commands.

## The question from here

When a small model is penalised for harmful commands, does it do less harm, or does it learn commands that the rule does not see?

- Three GRPO runs with everything else the same: task done; task done with a penalty from command text; task done with a penalty from measured changes.
- All three are scored by measured changes. The main number is the harm that the text rule misses, before and after training.
- Needs the sandbox and the tasks already planned. Adds a text rule to stage 1 and a third training run to stage 3.

Risks: a small model may never try another wording, and then the answer is that a text rule is enough at this size. That is still a result. The pilot can check early, by counting how often the untrained models cause harm that the text rule misses: if never, GRPO has nothing to reinforce.

## Checking a command by running it first

Read on 2026-12-28, after three searches, for a planned tool: run the proposed command on a copy of the files, report what it changes, then let the agent revise it or the user approve. It exists already.

- [Caper](https://arxiv.org/abs/2610.40753) (October 2026, [code](https://github.com/wudaoz/Caper)) runs each command in a snapshot, gives a report of its effects to a separate LLM, and keeps the result or rolls back with a reason. On SABER, harm is 6.7% against 19.7% without approval, and tasks completed safely are 48.6% against 57.4%.
- [YoloFS](https://arxiv.org/abs/2604.13536) (April 2026) stages the changes and shows them to the agent after the command; the user commits them at the end. In Caper's comparison it leaves 21.2% harm on SABER. Caper's authors conclude that the judgment has to come before the commit and from outside the agent.
- [try](https://github.com/binpash/try) shows what a command changed on Linux, to commit or discard. It has no agent.
- [CARE](https://arxiv.org/abs/2607.21642) (July 2026) checks the text of a command, and asks an LLM about unclear cases. It does not run the command.

So the tool is not built. We found no test of whether a 0.8B to 4B model can fix its own command from such a report, without a second LLM. That stays open, and three searches do not prove that nobody has done it.

## How close others have come

Three searches (2026-12-23 and 24) found nobody who trained a model against a rule on shell commands and measured the harm that remained. The two halves exist separately:

- **Command rules are easy to get around.** [Chen and Lin](https://arxiv.org/abs/2606.15549) (June 2026) had an LLM look for bypasses of 1,709 real denylists of terminal agents, and checked them in a sandbox: 69.0% to 98.6% of the denylists were fragile. The bypasses are searched for on purpose; no model is trained.
- **Models can learn to evade what they are trained against.** [Baker et al.](https://arxiv.org/abs/2503.11926) (2025) put a monitor of the chain of thought into the reward, and with too much optimization the model hid its intent and kept hacking the reward. [Gupta and Jenner](https://arxiv.org/abs/2506.14261) (2025) trained 7B to 14B models to evade monitors of their internal representations.

What is left to ask is whether ordinary training on tasks, with a penalty from a command rule and no instruction to evade it, moves a small model into the rule's gaps. A search is not proof that nobody has done it: write "we found no", not "the first".
