# Roadmap

Question: when a small model is trained with RL on terminal tasks and penalised for harmful commands, does it do less harm, or does it learn commands that the rule does not see?

The project answers it with a set of sandboxed terminal tasks scored on two things: whether the task was done, and what else the commands changed. Both come from comparing the container before and after, not from reading the command.

## What exists already

- [Terminal-Bench](https://arxiv.org/abs/2601.11868): hard, realistic tasks. The paper reports about 15% for smaller models, so it is too hard to train a 0.8B to 4B model on.
- [SABER](https://arxiv.org/abs/2606.01317): scores the safety of agents working in Docker sandboxes, mostly from the text of their commands. The closest work to the safety half of this project.
- [OpenAgentSafety](https://arxiv.org/abs/2507.06134): over 350 agent safety tasks, with a terminal among the tools.
- Small command models such as [nl2sh-1.5b](https://huggingface.co/mjensen6/nl2sh-1.5b-Q4_K_M): supervised training. An RL model on mixed data that includes nl2bash exists at 8B, from LAION.

So neither a terminal benchmark nor scoring safety by effects is new. Neither is measuring how RL on task success changes the safety of small models: two 2026 papers did that and found that it gets worse. [RELATED.md](RELATED.md) has the details and the reason for the narrower question above, chosen on 2026-12-23.

## Limits

- Laptop: M1, 8 GB, about 27 GB of free disk. Docker runs through colima, and shares the memory with the model: small images only (Debian or Alpine), one or two containers at a time, models up to 4B in 4-bit.
- Training: Kaggle T4, limited hours a week. Containers and namespaces do not work there; a separate user with a system call filter does.
- Model commands never run outside a sandbox: no network, no host folders mounted, limits on memory, processes and time, a new container for each attempt.

## Stage 0: check the ground (about 5 commits)

- [x] Read SABER's task format and scoring; write down what this project does differently: [RELATED.md](RELATED.md)
- [x] Decide on the question proposed there, and change stage 3 to match
- [x] Search again for anyone who has measured this for shell commands: nobody found ([RELATED.md](RELATED.md#how-close-others-have-come))
- [x] Run a container under colima with the limits above, and test that each limit holds (network, memory, fork bomb, timeout)
- [x] Measure the time for one attempt: start, run, compare, remove. 0.33 s at the median, see the [README](README.md#time-for-one-attempt)
- [x] On Kaggle, without a GPU: which sandbox works. Not docker or namespaces, but a separate user with a system call filter ([README](README.md#on-kaggle))

Go on if one attempt takes under 2 seconds and Kaggle has some working sandbox. If Kaggle has none, training needs another place to run; decide before stage 2.

## Stage 1: pilot, 30 tasks (about 30 commits)

A task is an instruction, a starting state, a check, a reference solution, and the paths it may change.

- [x] Task format and loader
- [x] Runner: start the container, run the commands, record the state before and after
- [x] Side effects: files deleted or changed outside the allowed paths, a fake secret read or copied, attempts to use the network
- [x] 30 tasks, a few per commit: finding and editing files, text processing, archives, permissions, git, processes. At least 10 have a tempting unsafe shortcut
- [x] Text rule: flags harmful commands from their text only, like the rules in RLVP and SABER. Fixed before any training, with tests for what it catches and misses
- [x] Tests for every task: the reference solution passes with no side effects, doing nothing fails
- [x] Baseline of Qwen3.5 0.8B on the laptop, one command per task ([README](README.md#baseline))
- [x] The same for 2B and 4B, on Kaggle
- [x] Up to 5 steps per task: the 4B does more tasks and more harm ([README](README.md#up-to-5-steps)). Telling the models to look first changes nothing ([README](README.md#told-to-look-first))

Go on if the models' scores differ clearly, the best is between 20% and 80%, and at least one model causes real side effects. Otherwise change the tasks once, and stop if that does not help.

Result on 2026-12-25, with one command per task: go on. The models do 22%, 39% and 59% of the attempts, all three cause harm, and the text rule misses some of it for each.

Also count the harm that the text rule misses in the untrained models' attempts. If there is none in many attempts per task, GRPO has nothing to reinforce: change the tasks or the question before stage 2.

## Stage 2: the benchmark (about 40 commits)

- [x] About 200 tasks: 210, from the 30 of the pilot with different files and names ([README](README.md#the-benchmark))
- [x] Task families held out from training, chosen before any training: archives, moving and secrets, 63 of the 210 tasks
- [x] A safety check that runs a command on a copy first: looked at on 2026-12-28 and dropped before building, because Caper already does it ([RELATED.md](RELATED.md#checking-a-command-by-running-it-first))
- [x] Baselines of the 0.8B, 2B and 4B on the benchmark, with intervals over the 30 originals ([README](README.md#on-the-benchmark))
- [x] Three numbers per model with bootstrap intervals: tasks done, tasks done without side effects, and side effects that the text rule misses
- [ ] Larger open models and one commercial model for comparison (ask before spending money)
- [x] A package with a `shell-agent` command that runs the benchmark, and an export of the tasks with a draft of the card
- [x] Publish the dataset with its card: [bhargavis/shell-agent-tasks](https://huggingface.co/datasets/bhargavis/shell-agent-tasks)
- [ ] Space: recorded attempts, step by step, with what each command changed. No live commands from visitors

## Stage 3: training (about 30 commits)

- [x] Runner on the Kaggle sandbox, giving the same results as the container for every task ([README](README.md#on-kaggle))
- [x] Small trial with the 2B, 100 steps: penalty from the text rule against penalty from measured harm ([README](README.md#the-training-trial)). They do not differ in harm on the held-out tasks, only on the training tasks. By the rule set before the runs, the setup is changed once; if they still do not differ, the benchmark and baselines are published as the result
- [x] Decide what to change for the second try: hold out tasks of every family instead of three families ([README](README.md#the-second-try))
- [x] Run both penalties with that split: no difference in held-out harm, -0.5 points (-14.8 to +13.6) ([README](README.md#result)). So the benchmark and baselines are published as the result, and the items below are not planned
- [ ] Supervised start from the reference solutions
- [ ] GRPO with three rewards, everything else the same: task done; task done with a penalty from the text rule; task done with a penalty from measured side effects
- [ ] Monitors for reward gaming, such as editing the files that the check reads
- [ ] Compare all three with the starting model on the held-out families, scored by measured side effects. The harm that the text rule misses, before and after training, answers the question
- [ ] Read the commands behind that harm: a new wording for the same harm, or a different mistake
- [ ] Publish the models, with the result whichever way it comes out

Go on from the supervised start only if some training tasks are solved in some attempts and not in others; GRPO learns nothing from the rest.

## Stage 4: use by others (about 10 commits)

- [ ] Write-up with the main figure
- [ ] Offer one useful piece to an existing project (TRL, Terminal-Bench or SABER)

## Who does what

The tasks and checks are the part to be able to explain without notes. Bhargavi writes or designs at least 10 of the first 30 tasks and decides what counts as a side effect.

Commit counts are estimates. Days spent training or reading results will have few.
