"""Dataset loaders: TriviaQA, HotpotQA, 2WikiMultihopQA, MuSiQue-Ans.

Closed-book: only the question and gold answers are ever read; context
paragraphs are ignored.

Dataset ids / schemas were verified against the Hugging Face Hub (Dec 2025):

====================  ====================================  =====================
dataset               hub source                            verified fields
====================  ====================================  =====================
triviaqa              mandarjoshi/trivia_qa, rc.nocontext    question, answer{value,
                                                            aliases,normalized_*}
hotpotqa              hotpotqa/hotpot_qa, distractor        id, question, answer,
                                                            type (bridge|comparison)
twikimultihop         framolfese/2WikiMultihopQA (parquet)   id, question, answer,
                      fallback voidful/2WikiMultihopQA       type, evidences
musique               dgslibisey/MuSiQue (jsonl)            id, question, answer,
                                                            answer_aliases, answerable
====================  ====================================  =====================

2WikiMultihopQA's official ``xanhho/2WikiMultihopQA`` is a loading script and
``datasets>=3`` refuses to run scripts, so a parquet mirror is used.
MuSiQue publishes train/validation only (no public test answers); all three
splits here are carved from the answerable training pool.

Gold aliases are stored RAW (not normalized); normalization happens once, in
``qprobe.data.labels``, so that the label code is the single definition.
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import List, Optional

from .schema import Example

logger = logging.getLogger(__name__)

#: (hub id, config) pairs tried in order for each dataset.
HUB_SOURCES = {
    "triviaqa": [("mandarjoshi/trivia_qa", "rc.nocontext")],
    "hotpotqa": [("hotpotqa/hotpot_qa", "distractor"), ("hotpotqa/hotpot_qa", "fullwiki")],
    "twikimultihop": [
        ("framolfese/2WikiMultihopQA", None),
        ("voidful/2WikiMultihopQA", None),
    ],
    "musique": [("dgslibisey/MuSiQue", None)],
}

#: Hugging Face splits exposed by each source.
HUB_SPLITS = {
    "triviaqa": {"train": "train", "validation": "train", "test": "train"},
    "hotpotqa": {"train": "train", "validation": "train", "test": "train"},
    "twikimultihop": {"train": "train", "validation": "train", "test": "train"},
    # MuSiQue has no public test split; carve everything from train.
    "musique": {"train": "train", "validation": "train", "test": "train"},
}

YES_NO_ANSWERS = {"yes", "no"}

_MUSIQUE_HOPS = re.compile(r"^(\d)hop", re.IGNORECASE)


def _is_yesno(answer: str) -> bool:
    return str(answer).strip().lower() in YES_NO_ANSWERS


def _load_hub_examples(
    dataset: str,
    split: str,
    train_size: int,
    val_size: int,
    test_size: int,
    include_yesno: bool,
) -> List[Example]:
    """Load one dataset from the hub into the unified schema."""
    from datasets import load_dataset

    hf_split = HUB_SPLITS.get(dataset, {}).get(split, "train")
    errors: list[str] = []
    for hub_id, config in HUB_SOURCES[dataset]:
        try:
            if config is None:
                stream = load_dataset(hub_id, split=hf_split, streaming=True)
            else:
                stream = load_dataset(hub_id, config, split=hf_split, streaming=True)
            examples = _convert_rows(
                dataset, hub_id, split, stream, train_size, val_size, test_size, include_yesno
            )
            if examples:
                logger.info("%s: loaded %d examples from %s", dataset, len(examples), hub_id)
                return examples
            errors.append(f"{hub_id}: returned 0 examples")
        except Exception as exc:  # noqa: BLE001 - try the next mirror, report all
            errors.append(f"{hub_id}: {type(exc).__name__}: {exc}")
            logger.warning("%s: hub source %s failed (%s)", dataset, hub_id, exc)
    raise RuntimeError(
        f"Could not load dataset {dataset!r} from any hub source. Tried:\n  "
        + "\n  ".join(errors)
        + "\nIf the hub is unreachable, place files under data/raw/<dataset>/ and set "
        "QPROBE_ALLOW_LOCAL_DATA=1."
    )


def _convert_rows(
    dataset: str,
    hub_id: str,
    split: str,
    rows,
    train_size: int,
    val_size: int,
    test_size: int,
    include_yesno: bool,
) -> List[Example]:
    """Convert hub rows to ``Example`` objects (no normalization of gold)."""
    examples: List[Example] = []
    wanted = train_size + val_size + test_size
    for index, row in enumerate(rows):
        if len(examples) >= wanted:
            break
        if dataset == "triviaqa":
            example = _convert_triviaqa(row, hub_id, split, index)
        elif dataset == "hotpotqa":
            example = _convert_hotpotqa(row, hub_id, split, index)
        elif dataset == "twikimultihop":
            example = _convert_twiki(row, hub_id, split, index)
        elif dataset == "musique":
            example = _convert_musique(row, hub_id, split, index)
        else:  # pragma: no cover - guarded by callers
            raise ValueError(f"Unknown dataset {dataset!r}")
        if example is None:
            continue
        if example.answer_is_yesno and not include_yesno:
            continue
        examples.append(example)
    return examples


def _convert_triviaqa(row, hub_id: str, split: str, index: int) -> Optional[Example]:
    answer = row.get("answer") or {}
    value = answer.get("value") if isinstance(answer, dict) else str(answer)
    aliases = list(answer.get("aliases") or []) if isinstance(answer, dict) else []
    gold = [value] + aliases if value else aliases
    gold = [g for g in gold if g]
    if not gold:
        return None
    question_id = str(row.get("question_id") or index)
    return Example(
        id=f"triviaqa_{question_id}",
        dataset="triviaqa",
        question=str(row.get("question", "")),
        gold_answers=gold,
        qtype=None,
        hops=1,
        answer_is_yesno=_is_yesno(value or ""),
    )


def _convert_hotpotqa(row, hub_id: str, split: str, index: int) -> Optional[Example]:
    answer = str(row.get("answer", "")).strip()
    if not answer:
        return None
    raw_id = str(row.get("id") or f"{split}_{index}")
    return Example(
        id=f"hotpotqa_{raw_id}",
        dataset="hotpotqa",
        question=str(row.get("question", "")),
        gold_answers=[answer],
        qtype=str(row.get("type")) if row.get("type") is not None else None,
        hops=2,
        answer_is_yesno=_is_yesno(answer),
    )


def _convert_twiki(row, hub_id: str, split: str, index: int) -> Optional[Example]:
    raw_id = row.get("id") or row.get("_id") or f"{split}_{index}"
    answer = str(row.get("answer", "")).strip()
    if not answer:
        return None
    qtype = row.get("type")
    return Example(
        id=f"twikimultihop_{raw_id}",
        dataset="twikimultihop",
        question=str(row.get("question", "")),
        gold_answers=[answer],
        qtype=str(qtype) if qtype is not None else None,
        # 2WikiMultihopQA exposes no hop-count field; do not invent one.
        hops=None,
        answer_is_yesno=_is_yesno(answer),
    )


def _convert_musique(row, hub_id: str, split: str, index: int) -> Optional[Example]:
    if row.get("answerable") is False:
        return None
    raw_id = str(row.get("id") or row.get("question_id") or f"{split}_{index}")
    answer = str(row.get("answer", "")).strip()
    if not answer:
        return None
    aliases = [str(a) for a in (row.get("answer_aliases") or []) if a]
    gold = [answer] + aliases
    match = _MUSIQUE_HOPS.match(raw_id)
    hops = int(match.group(1)) if match else None
    return Example(
        id=f"musique_{raw_id}",
        dataset="musique",
        question=str(row.get("question", "")),
        gold_answers=gold,
        qtype=None,
        hops=hops,
        answer_is_yesno=_is_yesno(answer),
    )


# --------------------------------------------------------------------------- #
# Local-file fallback (offline runs)
# --------------------------------------------------------------------------- #


def _local_raw_dir(dataset: str) -> Path:
    from qprobe.config import REPO_ROOT

    return Path(os.environ.get("QPROBE_DATA_RAW", REPO_ROOT / "data" / "raw")) / dataset


def _load_local_examples(dataset: str, split: str, sizes) -> List[Example] | None:
    """Load from ``data/raw/<dataset>`` if present; else ``None``."""
    raw_dir = _local_raw_dir(dataset)
    if not raw_dir.exists():
        return None
    candidates = {
        "triviaqa": ["train.json", "validation.json", "dev.json"],
        "hotpotqa": ["hotpot_train_v1.1.json", "train.json"],
        "twikimultihop": ["train.json", "dev.json"],
        "musique": ["musique_ans_v1.0_train.jsonl", "train.jsonl", "train.json"],
    }[dataset]
    files = [raw_dir / name for name in candidates if (raw_dir / name).exists()]
    if not files:
        return None
    train_size, val_size, test_size, include_yesno = sizes
    rows: List[dict] = []
    for file in files:
        if file.suffix == ".jsonl":
            with open(file, "r", encoding="utf-8") as handle:
                rows.extend(json.loads(line) for line in handle if line.strip())
        else:
            with open(file, "r", encoding="utf-8") as handle:
                payload = json.load(handle)
            rows.extend(payload.get("Data", payload) if isinstance(payload, dict) else payload)
        if len(rows) >= train_size + val_size + test_size:
            break
    examples: List[Example] = []
    for row in rows:
        example = _convert_rows(
            dataset, str(files[0]), split, [row], train_size, val_size, test_size, include_yesno
        )
        examples.extend(example)
        if len(examples) >= train_size + val_size + test_size:
            break
    logger.info("%s: loaded %d examples from %s", dataset, len(examples), raw_dir)
    return examples


def _load(
    dataset: str, split: str, train_size: int, val_size: int, test_size: int, include_yesno: bool
) -> List[Example]:
    local = _load_local_examples(
        dataset, split, (train_size, val_size, test_size, include_yesno)
    )
    if local is not None:
        return local
    return _load_hub_examples(
        dataset, split, train_size, val_size, test_size, include_yesno
    )


def load_triviaqa(
    split: str = "train",
    train_size: int = 2000,
    val_size: int = 500,
    test_size: int = 1000,
    include_yesno: bool = True,
) -> List[Example]:
    """TriviaQA rc.nocontext; gold = answer value + aliases (single-hop)."""
    return _load("triviaqa", split, train_size, val_size, test_size, include_yesno)


def load_hotpotqa(
    split: str = "train",
    train_size: int = 500,
    val_size: int = 200,
    test_size: int = 1000,
    include_yesno: bool = False,
) -> List[Example]:
    """HotpotQA distractor (question only); qtype = bridge/comparison, hops = 2."""
    return _load("hotpotqa", split, train_size, val_size, test_size, include_yesno)


def load_twikimultihop(
    split: str = "train",
    train_size: int = 500,
    val_size: int = 200,
    test_size: int = 1000,
    include_yesno: bool = False,
) -> List[Example]:
    """2WikiMultihopQA; qtype from the ``type`` field, hops unknown (None)."""
    return _load("twikimultihop", split, train_size, val_size, test_size, include_yesno)


def load_musique(
    split: str = "train",
    train_size: int = 500,
    val_size: int = 200,
    test_size: int = 2000,
    include_yesno: bool = False,
) -> List[Example]:
    """MuSiQue-Ans (answerable only); hops parsed from the ``2hop__`` id prefix."""
    return _load("musique", split, train_size, val_size, test_size, include_yesno)


LOADERS = {
    "triviaqa": load_triviaqa,
    "hotpotqa": load_hotpotqa,
    "twikimultihop": load_twikimultihop,
    "musique": load_musique,
}


def load_dataset_split(dataset: str, split: str = "train", **kwargs) -> List[Example]:
    """Factory: load ``dataset`` by name, forwarding split sizes as kwargs."""
    try:
        loader = LOADERS[dataset]
    except KeyError:
        raise ValueError(f"Unknown dataset {dataset!r}; known: {sorted(LOADERS)}") from None
    return loader(split=split, **kwargs)
