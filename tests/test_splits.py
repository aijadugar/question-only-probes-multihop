"""Deterministic splits: stability, disjointness, de-duplication, JSONL round trip."""

from __future__ import annotations

import json

from qprobe.data.schema import Example
from qprobe.data.splits import (
    dedupe_examples,
    deterministic_split,
    filter_yesno,
    prepare_splits,
    read_split,
    remove_cross_split_duplicates,
    report_cross_split_question_clashes,
    stable_rank,
    write_split,
)


def make_examples(n: int, prefix: str = "q") -> list[Example]:
    return [
        Example(id=f"{prefix}{i}", dataset="toy", question=f"Question number {i}?", gold_answers=[f"a{i}"])
        for i in range(n)
    ]


def test_stable_rank_is_deterministic_and_seed_dependent():
    assert stable_rank("q1", 42) == stable_rank("q1", 42)
    assert stable_rank("q1", 42) != stable_rank("q1", 43)


def test_deterministic_split_is_order_independent_and_disjoint():
    examples = make_examples(30)
    a = deterministic_split(examples, 10, 5, 10, seed=7)
    shuffled = list(reversed(examples))
    b = deterministic_split(shuffled, 10, 5, 10, seed=7)
    assert [[e.id for e in part] for part in a] == [[e.id for e in part] for part in b]
    ids = [e.id for part in a for e in part]
    assert len(ids) == len(set(ids)) == 25


def test_split_truncates_when_pool_is_small():
    examples = make_examples(6)
    train, val, test = deterministic_split(examples, 10, 5, 10, seed=1)
    assert (len(train), len(val), len(test)) == (6, 0, 0)


def test_filter_yesno_reports_counts():
    examples = make_examples(6)
    examples[0].answer_is_yesno = True
    examples[1].answer_is_yesno = True
    kept, stats = filter_yesno(examples, include_yesno=False)
    assert len(kept) == 4
    assert stats == {"before": 6, "yesno_filtered": 2, "after": 4}
    kept_all, stats_all = filter_yesno(examples, include_yesno=True)
    assert len(kept_all) == 6 and stats_all["yesno_filtered"] == 0


def test_dedupe_examples_keeps_one_per_normalized_question():
    examples = make_examples(5)
    examples.append(Example(id="dup", dataset="toy", question="QUESTION NUMBER 3?"))
    kept, removed = dedupe_examples(examples)
    assert removed == 1
    assert len(kept) == 5


def test_remove_cross_split_duplicates():
    train = [Example(id="t", dataset="d", question="Shared?")]
    val = [Example(id="v", dataset="d", question="Also shared?")]
    test = [
        Example(id="e1", dataset="d", question="shared"),
        Example(id="e2", dataset="d", question="also shared?"),
        Example(id="e3", dataset="d", question="unique"),
    ]
    _, _, kept, removed = remove_cross_split_duplicates(train, val, test)
    assert removed == 2
    assert [e.id for e in kept] == ["e3"]


def test_write_and_read_split_round_trip(tmp_path):
    examples = make_examples(4)
    examples[0].hops = 2
    examples[0].qtype = "bridge"
    examples[0].answer_is_yesno = True
    path = tmp_path / "toy_test.jsonl"
    write_split(path, examples)
    restored = read_split(path)
    assert [e.id for e in restored] == [e.id for e in examples]
    assert restored[0].hops == 2
    assert restored[0].qtype == "bridge"
    assert restored[0].answer_is_yesno is True
    with open(path, "r", encoding="utf-8") as handle:
        assert json.loads(handle.readline())["dataset"] == "toy"


def test_prepare_splits_with_a_fake_loader(tmp_path):
    def loader(dataset, split, **kwargs):
        return make_examples(40, prefix=f"{dataset}_")

    result = prepare_splits(
        "toy",
        train_size=20,
        val_size=5,
        test_size=10,
        seed=3,
        out_dir=tmp_path,
        loader=loader,
    )
    assert result["stats"].counts == {"train": 20, "val": 5, "test": 10}
    assert (tmp_path / "toy_train.jsonl").exists()
    assert (tmp_path / "toy_test.jsonl").exists()


def test_report_cross_split_question_clashes(caplog):
    train = [Example(id="t", dataset="d", question="Same?")]
    test = [Example(id="e", dataset="d", question="same")]
    clashes = report_cross_split_question_clashes(train, test)
    assert clashes == {"same": ["e"]}
    assert "shared between probe-train and test" in caplog.text
