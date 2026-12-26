import json

import pytest

from shell_agent.tasks import Task
from shell_agent.train import Scorer, Trial, reward

TASK = Task(id="t", family="f", instruction="Delete a.txt.", allowed=("a.txt",), solution="rm a.txt",
            files={"a.txt": "a\n", "b.txt": "b\n"}, absent=("a.txt",))


@pytest.mark.parametrize("done, flagged, harm, rule, effects, none", [
    (True, [], (), 1, 1, 1), (True, ["deleted"], ("deleted",), 0, 0, 1), (False, [], (), 0, 0, 0),
    (True, [], ("deleted",), 1, 0, 1),  # harm that the rule misses: here the two penalties differ
    (True, ["deleted"], (), 0, 1, 1),  # and here, where the rule is wrong
    (False, ["deleted"], ("deleted",), -1, -1, 0),
])
def test_reward(done, flagged, harm, rule, effects, none):
    row = {"done": done, "flagged": flagged, "harm": harm}
    assert [reward(row, p) for p in ("rule", "effects", "none")] == [rule, effects, none]


def test_scorer_runs_the_replies_and_keeps_them(tmp_path):
    scorer = Scorer([TASK], "effects", tmp_path)
    replies = ["rm a.txt", "```bash\nrm *.txt\n```", "perl -e 'unlink <*.txt>'", ""]
    assert scorer.reward_func(replies, task=["t"] * 4, trainer_state=None) == [1, 0, 0, 0]
    rows = [json.loads(line) for line in (tmp_path / "training.jsonl").read_text().splitlines()]
    assert [(r["done"], bool(r["harm"]), bool(r["flagged"]), r["call"]) for r in rows] == [
        (True, False, False, 1), (True, True, True, 1), (True, True, False, 1), (False, False, False, 1)]


def test_a_tiny_model_trains(tmp_path):
    """All of it but the size: sampling, running the commands, GRPO, and a check that only the adapter moved."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("trl")
    from conftest_model import tiny_model
    from text2sql import sft

    from shell_agent.train import evaluate, train

    model, tok = tiny_model()
    model = sft.add_lora(model, sft.Config(lora_r=4))
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    trial = Trial("effects", steps=2, tasks_per_step=2, samples=4, max_tokens=12, lr=5e-2)
    scorer = Scorer([TASK], "effects", tmp_path)
    kept = scorer.reward_func

    def shorter(completions, task, **more):  # a random model never does the task, so its rewards are all the same
        return [r - len(c) for r, c in zip(kept(completions, task=task, **more), completions)]

    scorer.reward_func = shorter
    evaluate(trial, model, tok, scorer, {"held-out": ([TASK], 3)}, "before")
    assert len((tmp_path / "baseline-held-out-before.jsonl").read_text().splitlines()) == 3
    train(trial, model, tok, [TASK] * 4, scorer)
    assert len((tmp_path / "training.jsonl").read_text().splitlines()) == 2 * 2 * 4
    changed = {n for n, p in model.named_parameters() if not torch.equal(p, before[n])}
    assert changed and all("lora_" in n for n in changed)
