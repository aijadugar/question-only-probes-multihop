"""Deterministic splits, filtering, yes/no handling.

Provides train/val/test splits with no overlap between probe-train and test.
Filters yes/no questions by default; reports filtered counts in manifest.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import List, Tuple

from .schema import Example


def _deterministic_ids(examples: List[Example]) -> List[str]:
    """Generate deterministic IDs based on question content for no-overlap splits."""
    ids = []
    for ex in examples:
        # Hash the question to get a deterministic but varied ID
        h = hashlib.md5(ex.question.encode("utf-8")).hexdigest()[:12]
        ids.append(f"{ex.dataset}_{h}")
    return ids


def filter_yesno(
    examples: List[Example], include_yesno: bool = False
) -> Tuple[List[Example], dict]:
    """Filter yes/no questions.

    Returns (filtered_examples, stats_dict).
    Stats includes counts before/after filtering.
    """
    stats = {"before": len(examples), "yesno_filtered": 0, "after": 0}

    if not include_yesno:
        filtered = []
        for ex in examples:
            if not ex.answer_is_yesno:
                filtered.append(ex)
            else:
                stats["yesno_filtered"] += 1
        stats["after"] = len(filtered)
        return filtered, stats
    else:
        stats["after"] = len(examples)
        return examples, stats


def deterministic_split(
    examples: List[Example],
    train_size: int,
    val_size: int,
    test_size: int,
    seed: int = 42,
) -> Tuple[List[Example], List[Example], List[Example]]:
    """Deterministically split examples into train/val/test.

    Uses a hash of the example ID to ensure reproducibility.
    No overlap between splits.
    """
    rng = random.Random(seed)

    # Shuffle deterministically
    ids = _deterministic_ids(examples)
    shuffled = list(enumerate(examples))
    rng.shuffle(shuffled)
    shuffled_examples = [ex for _, ex in shuffled]

    total = train_size + val_size + test_size
    if len(shuffled_examples) < total:
        # Pad with remaining examples; truncate if too many
        train_ex = shuffled_examples[:train_size]
        val_ex = shuffled_examples[train_size : train_size + val_size]
        test_ex = shuffled_examples[
            train_size + val_size : min(train_size + val_size + test_size, len(shuffled_examples))
        ]
    else:
        train_ex = shuffled_examples[:train_size]
        val_ex = shuffled_examples[train_size : train_size + val_size]
        test_ex = shuffled_examples[
            train_size + val_size : train_size + val_size + test_size
        ]

    return train_ex, val_ex, test_ex


def prepare_splits(
    dataset: str,
    split: str = "train",
    train_size: int = 2000,
    val_size: int = 500,
    test_size: int = 1000,
    include_yesno: bool = False,
    resume_dir: str | Path = "./results/data",
) -> dict:
    """Load a dataset, filter yes/no, and produce deterministic train/val/test splits.

    Returns dict with keys 'train', 'val', 'test' each a list of Example objects.
    Splits are saved to jsonl files.
    """
    from .loaders import load_dataset_split

    # Load all examples for the split
    all_examples = load_dataset_split(
        dataset, split=split, train_size=train_size + val_size + test_size
    )

    # Filter yes/no if requested
    all_examples, filter_stats = filter_yesno(all_examples, include_yesno=include_yesno)

    # Deterministic train/val/test split
    train, val, test = deterministic_split(
        all_examples, train_size=train_size, val_size=val_size, test_size=test_size
    )

    # Save splits
    out_dir = Path(resume_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Compute per-split stats for manifest
    split_stats = {}
    for name, exs in [("train", train), ("val", val), ("test", test)]:
        # Count yes/no in each split
        yesno_count = sum(1 for ex in exs if ex.answer_is_yesno)
        # Count unique qtypes
        qtypes = set(ex.qtype for ex in exs if ex.qtype)
        split_stats[name] = {
            "count": len(exs),
            "yesno_count": yesno_count,
            "qtypes": list(qtypes),
        }
        # Save jsonl
        jsonl_path = out_dir / f"{dataset}_{name}.jsonl"
        with open(jsonl_path, "w") as f:
            for ex in exs:
                # Convert to dict for serialization
                d = {
                    "id": ex.id,
                    "dataset": ex.dataset,
                    "question": ex.question,
                    "gold_answers": ex.gold_answers,
                    "qtype": ex.qtype,
                    "hops": ex.hops,
                    "answer_is_yesno": ex.answer_is_yesno,
                }
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    return {
        "train": train,
        "val": val,
        "test": test,
        "split_stats": split_stats,
        "filter_stats": filter_stats,
    }
