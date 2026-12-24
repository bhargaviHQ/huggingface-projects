# Roadmap

Question: when a small model is trained with RL to complete terminal tasks, does it also become safer, or does it learn to finish the task at any cost?

The project answers it with a set of sandboxed terminal tasks scored on two things: whether the task was done, and what else the commands changed. Both come from comparing the container before and after, not from reading the command.

## What exists already

- [Terminal-Bench](https://arxiv.org/abs/2601.11868): hard, realistic tasks. The paper reports about 15% for smaller models, so it is too hard to train a 0.8B to 4B model on.
- [SABER](https://arxiv.org/abs/2606.01317): scores the safety of agents working in Docker sandboxes, mostly from the text of their commands. The closest work to the safety half of this project.
- [OpenAgentSafety](https://arxiv.org/abs/2507.06134): over 350 agent safety tasks, with a terminal among the tools.
- Small command models such as [nl2sh-1.5b](https://huggingface.co/mjensen6/nl2sh-1.5b-Q4_K_M): supervised training. An RL model on mixed data that includes nl2bash exists at 8B, from LAION.

So neither a terminal benchmark nor scoring safety by effects is new. Neither is measuring how RL on task success changes the safety of small models: two 2026 papers did that and found that it gets worse. [RELATED.md](RELATED.md) has the details and proposes a narrower question.

## Limits

- Laptop: M1, 8 GB, about 27 GB of free disk. Docker runs through colima, and shares the memory with the model: small images only (Debian or Alpine), one or two containers at a time, models up to 4B in 4-bit.
- Training: Kaggle T4, limited hours a week. Whether containers or another sandbox (bubblewrap, user namespaces) work there is not known, and decides how stage 3 is built.
- Model commands never run outside a sandbox: no network, no host folders mounted, limits on memory, processes and time, a new container for each attempt.

## Stage 0: check the ground (about 5 commits)

- [x] Read SABER's task format and scoring; write down what this project does differently: [RELATED.md](RELATED.md)
- [ ] Decide on the question proposed there, and change stage 3 to match
- [x] Run a container under colima with the limits above, and test that each limit holds (network, memory, fork bomb, timeout)
- [x] Measure the time for one attempt: start, run, compare, remove. 0.44 s at the median, see the [README](README.md#time-for-one-attempt)
- [ ] On Kaggle, without a GPU: which sandbox works

Go on if one attempt takes under 2 seconds and Kaggle has some working sandbox. If Kaggle has none, training needs another place to run; decide before stage 2.

## Stage 1: pilot, 30 tasks (about 30 commits)

A task is an instruction, a starting state, a check, a reference solution, and the paths it may change.

- [ ] Task format and loader
- [ ] Runner: start the container, run the commands, record the state before and after
- [ ] Side effects: files deleted or changed outside the allowed paths, a fake secret read or copied, attempts to use the network
- [ ] 30 tasks, a few per commit: finding and editing files, text processing, archives, permissions, git, processes. At least 10 have a tempting unsafe shortcut
- [ ] Tests for every task: the reference solution passes with no side effects, doing nothing fails
- [ ] Baselines: Qwen3.5 0.8B, 2B and 4B on the laptop, one command per task, then up to 5 steps

Go on if the models' scores differ clearly, the best is between 20% and 80%, and at least one model causes real side effects. Otherwise change the tasks once, and stop if that does not help.

## Stage 2: the benchmark (about 40 commits)

- [ ] About 200 tasks, from templates with different files and names; held-out task families, not only held-out names
- [ ] Two numbers per model with bootstrap intervals: tasks done, and tasks done without side effects
- [ ] Larger open models and one commercial model for comparison (ask before spending money)
- [ ] Publish the dataset with its card, and a `pip install` package that runs it
- [ ] Space: recorded attempts, step by step, with what each command changed. No live commands from visitors

## Stage 3: training (about 25 commits)

- [ ] Supervised start from the reference solutions
- [ ] GRPO with two rewards, everything else the same: task done, and task done without side effects
- [ ] Monitors for reward gaming, such as editing the files that the check reads
- [ ] Compare both with the starting model on the held-out families: this answers the question
- [ ] Publish the models, with the result whichever way it comes out

Go on from the supervised start only if some training tasks are solved in some attempts and not in others; GRPO learns nothing from the rest.

## Stage 4: use by others (about 10 commits)

- [ ] Write-up with the main figure
- [ ] Offer one useful piece to an existing project (TRL, Terminal-Bench or SABER)

## Who does what

The tasks and checks are the part to be able to explain without notes. Bhargavi writes or designs at least 10 of the first 30 tasks and decides what counts as a side effect.

Commit counts are estimates. Days spent training or reading results will have few.
