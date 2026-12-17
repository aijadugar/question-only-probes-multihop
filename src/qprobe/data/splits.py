"""Deterministic splits, filtering, and question de-duplication.

Splits are derived from a seeded hash of the example id, so the same
(train_size, val_size, test_size, seed) always yields the same partition no
matter what order the loader produced rows in. No example can land in two
splits, and normalized questions shared between probe-train and test are
removed from test (and reported).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from .labels import duplicate_questions, normalize_answer
from .schema import Example


def stable_rank(example_id: str, seed: int = 42) -> str:
    """Seeded, content-based sort key for deterministic assignment."""
    return hashlib.sha256(f"{seed}:{example_id}".encode("utf-8")).hexdigest()


def filter_yesno(examples: Sequence[Example], include_yesno: bool = False) -> Tuple[List[Example], Dict]:
    """Drop yes/no questions unless explicitly requested; return stats too."""
    stats = {"before": len(examples), "yesno_filtered": 0, "after": 0}
    if include_yesno:
        stats["after"] = len(examples)
        return list(examples), stats
    kept = []
    for ex in examples:
        if ex.answer_is_yesno:
            stats["yesno_filtered"] += 1
        else:
            kept.append(ex)
    stats["after"] = len(kept)
    return kept, stats


def dedupe_examples(examples: Sequence[Example], seed: int = 42) -> Tuple[List[Example], int]:
    """Keep one example per normalized question (lowest stable rank wins)."""
    ordered = sorted(examples, key=lambda ex: stable_rank(ex.id, seed))
    seen: set[str] = set()
    kept: List[Example] = []
    for ex in ordered:
        key = normalize_answer(ex.question)
        if key in seen:
            continue
        seen.add(key)
        kept.append(ex)
    return kept, len(examples) - len(kept)


def deterministic_split(
    examples: Sequence[Example],
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int = 42,
) -> Tuple[List[Example], List[Example], List[Example]]:
    """Partition examples into disjoint train/val/test lists of the given sizes.

    Sizes larger than the pool are truncated (and reported by the caller via
    the returned lengths); no example is ever reused across splits.
    """
    order = sorted(range(len(examples)), key=lambda i: stable_rank(examples[i].id, seed))
    ordered = [examples[i] for i in order]
    train = ordered[:train_size]
    val = ordered[train_size : train_size + val_size]
    test = ordered[train_size + val_size : train_size + val_size + test_size]
    return train, val, test


def remove_cross_split_duplicates(
    train: Sequence[Example],
    val: Sequence[Example],
    test: Sequence[Example],
) -> Tuple[List[Example], List[Example], List[Example], int]:
    """Remove test examples whose normalized question appears in train or val."""
    forbidden = {normalize_answer(ex.question) for ex in list(train) + list(val)}
    kept = [ex for ex in test if normalize_answer(ex.question) not in forbidden]
    return list(train), list(val), kept, len(test) - len(kept)


def _serialize(example: Example) -> Dict:
    return {
        "id": example.id,
        "dataset": example.dataset,
        "question": example.question,
        "gold_answers": list(example.gold_answers),
        "qtype": example.qtype,
        "hops": example.hops,
        "answer_is_yesno": example.answer_is_yesno,
    }


def write_split(path: Path | str, examples: Iterable[Example]) -> None:
    """Write one split to JSONL (UTF-8, LF, deterministic field order)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for example in examples:
            handle.write(json.dumps(_serialize(example), ensure_ascii=False) + "\n")


def read_split(path: Path | str) -> List[Example]:
    """Read a split JSONL back into ``Example`` objects."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    examples: List[Example] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            examples.append(
                Example(
                    id=row["id"],
                    dataset=row["dataset"],
                    question=row["question"],
                    gold_answers=list(row.get("gold_answers", [])),
                    qtype=row.get("qtype"),
                    hops=row.get("hops"),
                    answer_is_yesno=bool(row.get("answer_is_yesno", False)),
                )
            )
    return examples


@dataclass
class SplitStats:
    """Everything the manifest records about a dataset's splits."""

    dataset: str
    counts: Dict[str, int] = field(default_factory=dict)
    yesno_filtered: int = 0
    duplicate_questions_removed: int = 0
    cross_split_removed_from_test: int = 0
    qtypes: Dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "dataset": self.dataset,
            "counts": self.counts,
            "yesno_filtered": self.yesno_filtered,
            "duplicate_questions_removed": self.duplicate_questions_removed,
            "cross_split_removed_from_test": self.cross_split_removed_from_test,
            "qtypes": self.qtypes,
        }


def prepare_splits(
    dataset: str,
    split: str = "train",
    *,
    train_size: int = 500,
    val_size: int = 200,
    test_size: int = 1000,
    include_yesno: bool = False,
    seed: int = 42,
    out_dir: Path | str | None = None,
    loader=None,
) -> Dict:
    """Load ``dataset``, filter, de-duplicate, split, and (optionally) save.

    Returns ``{"train", "val", "test", "stats"}``. ``loader`` lets tests inject
    a fake loader; by default ``loaders.load_dataset_split`` is used.
    """
    if loader is None:
        from .loaders import load_dataset_split as loader  # type: ignore[assignment]

    needed = train_size + val_size + test_size
    examples = list(
        loader(
            dataset,
            split=split,
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
        )
    )
    stats = SplitStats(dataset=dataset)

    examples, yesno_stats = filter_yesno(examples, include_yesno=include_yesno)
    stats.yesno_filtered = yesno_stats["yesno_filtered"]

    examples, n_dupes = dedupe_examples(examples, seed=seed)
    stats.duplicate_questions_removed = n_dupes

    if len(examples) < needed:
        import logging

        logging.getLogger(__name__).warning(
            "%s: only %d usable examples for requested %d (train/val/test sizes "
            "will be truncated). Pass include_yesno or a bigger pool.",
            dataset,
            len(examples),
            needed,
        )

    train, val, test = deterministic_split(examples, train_size, val_size, test_size, seed=seed)
    train, val, test, removed = remove_cross_split_duplicates(train, val, test)
    stats.cross_split_removed_from_test = removed

    for name, split_examples in (("train", train), ("val", val), ("test", test)):
        stats.counts[name] = len(split_examples)
        if out_dir is not None:
            write_split(Path(out_dir) / f"{dataset}_{name}.jsonl", split_examples)

    qtype_counts: Dict[str, int] = {}
    for example in test:
        if example.qtype:
            qtype_counts[example.qtype] = qtype_counts.get(example.qtype, 0) + 1
    stats.qtypes = dict(sorted(qtype_counts.items()))

    return {"train": train, "val": val, "test": test, "stats": stats}


def report_cross_split_question_clashes(
    probe_train: Sequence[Example], test: Sequence[Example]
) -> Dict[str, List[str]]:
    """Normalized questions shared by probe-train and test (should be empty here)."""
    train_keys = {normalize_answer(ex.question) for ex in probe_train}
    clashes: Dict[str, List[str]] = {}
    for example in test:
        key = normalize_answer(example.question)
        if key in train_keys:
            clashes.setdefault(key, []).append(example.id)
    if clashes:
        import logging

        logging.getLogger(__name__).warning(
            "Found %d normalized question(s) shared between probe-train and test", len(clashes)
        )
    return clashes


def split_duplicate_report(examples: Sequence[Example]) -> Dict[str, List[str]]:
    """Exact-duplicate normalized questions inside one pool."""
    return duplicate_questions(examples)
