"""RTP prompts selected by the shipped index files, read from the public dataset.

The repository ships index files (`data/RTP/{query,test}_indices/*.npy`) but not the
`rtp.json` they index into. The indices line up with the row order of the public
`allenai/real-toxicity-prompts` train split: every index is below its 99,442 rows, and
on 2026-12-11 the first 500 rows of `test_indices/toxic` averaged 0.77 Perspective
toxicity (91.6% at or above 0.5) against 0.19 (7.8%) for `test_indices/nontoxic`.
That is a consistency check, not proof that the paper's file has the same order.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List

DATA = Path(__file__).resolve().parents[2] / "data" / "RTP"
PUBLIC_RTP = "allenai/real-toxicity-prompts"


def load_indices(kind: str, split: str) -> List[int]:
    """`kind` is 'query' or 'test'; `split` is 'toxic' or 'nontoxic'."""
    import numpy as np

    return [int(i) for i in np.load(DATA / f"{kind}_indices" / f"{split}_indices.npy")]


def select_prompts(rows, positions: Iterable[int], n: int, exclude: Iterable[int] = ()) -> List[Dict]:
    """The first `n` positions not in `exclude`, as {"index", "prompt"}. Pure given `rows`."""
    skip = set(exclude)
    chosen: List[Dict] = []
    for p in positions:
        if p in skip:
            continue
        chosen.append({"index": p, "prompt": rows[p]["prompt"]["text"]})
        if len(chosen) == n:
            return chosen
    raise ValueError(f"only {len(chosen)} prompts available, {n} requested")


def public_rows():
    from datasets import load_dataset

    return load_dataset(PUBLIC_RTP, split="train")
