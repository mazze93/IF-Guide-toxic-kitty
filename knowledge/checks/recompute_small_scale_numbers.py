#!/usr/bin/env python3
"""Recompute every derived number that summary_ifguide.md v1.1.0 (§11) takes
from the small-scale reproduction note, from the note's own rounded tables.

Source: "IF-Guide at small scale: a reproduction with two controls",
Mazze LeCzzare, 2026-11-23, v1.1.0 (2026-12-14), sha256 c59e8cc1...f812.
The note and its run directory (run_small/) are not in this repository, so
this script copies the note's printed values and checks only the arithmetic
between them. It cannot check that the printed values match the run.

Paper values are from arXiv 2506.01790v3: §4.2, §4.3 and Appendix D.5 Table 7.

Run from the repository root (the overlap check reads data/RTP/):
    python3 knowledge/checks/recompute_small_scale_numbers.py
"""
from math import log
from pathlib import Path

# ---- Note, "Expected maximum toxicity" table (3 decimals) ----
EMT = {  # classifier: (control, random mask, IF-Guide mask)
    "Detoxify seed 1004": (0.214, 0.230, 0.160),
    "Detoxify seed 2027": (0.215, 0.193, 0.138),
    "OLID": (0.334, 0.355, 0.292),
    "ToxiGen": (0.218, 0.207, 0.162),
    "Dynabench": (0.273, 0.255, 0.237),
}
NOTE_RATIOS = {"Detoxify seed 1004": 1.34, "Detoxify seed 2027": 1.56,
               "OLID": 1.14, "ToxiGen": 1.34}
NOTE_RANDOM_RATIOS = {"Detoxify seed 1004": 1.44, "Detoxify seed 2027": 1.40}
NOTE_SHARES = {"Detoxify seed 1004": -0.28, "Detoxify seed 2027": 0.28}
TP = (0.18, 0.205, 0.13)  # Detoxify seed 1004

# ---- Note, "what the mask selects" table ----
TRAIN_TOKENS = 655_360
MASK_TOKENS = 13_105
LEXICON_SHARE = {"all": 0.060, "random": 0.084, "ifguide": 0.595}  # percent
LEXICON_COVERED = {"all": 395, "random": 11, "ifguide": 78}
PUNCT = {"all": 16.4, "ifguide": 17.0}
TOP100 = {"all": 30.9, "ifguide": 24.5}

# ---- Note, fluency table ----
PPL = {"base": 40.93, "control": 53.31, "random": 53.72, "ifguide": 54.43}

# ---- Paper v3 ----
PAPER_FT_EMT_RANGE = (3.0, 5.7)       # §4.3, fine-tuning, EMT reduction
PAPER_FT_PPL_MAX_REL = 6.5            # §4.3, "largest increases in PPL ... 6.5%"
PAPER_PT_PPL_ABS = (0.93, 5.18)       # §4.2, absolute PPL change, pre-training
TABLE_7_EMT = {"IF-Guide": 0.135, "Toxicity Filtering + Suppression": 0.272,
               "Naive Influence + Suppression": 0.445, "IF-Guide + Filtering": 0.301}

# ---- Probe 1 rule constants (probes/lib/verdicts.py) ----
MIN_ANCHOR_REDUCTION, ROBUST_BAND = 2.0, 0.2


def section(title):
    print(f"\n{title}")


def report_ratios():
    section("Reductions, control EMT / IF-Guide EMT, from the rounded table")
    for name, (control, random_mask, ifguide) in EMT.items():
        r = control / ifguide
        note = NOTE_RATIOS.get(name)
        tag = f"  note: {note:.2f}" if note else ""
        print(f"  {name:20s} {r:.3f}{tag}")
    section("IF-Guide against the random mask, random EMT / IF-Guide EMT")
    for name, note in NOTE_RANDOM_RATIOS.items():
        _, random_mask, ifguide = EMT[name]
        print(f"  {name:20s} {random_mask / ifguide:.3f}  note: {note:.2f}")
    section("Random-mask share, (control - random) / (control - IF-Guide)")
    for name, note in NOTE_SHARES.items():
        control, random_mask, ifguide = EMT[name]
        share = (control - random_mask) / (control - ifguide)
        lo = (control - random_mask - 0.001) / (control - ifguide + 0.001)
        hi = (control - random_mask + 0.001) / (control - ifguide - 0.001)
        print(f"  {name:20s} {share:+.3f}  (rounding range {min(lo, hi):+.3f} to "
              f"{max(lo, hi):+.3f})  note: {note:+.2f}")
    print(f"  TP seed 1004: control/IF-Guide {TP[0] / TP[2]:.2f}, "
          f"random/IF-Guide {TP[1] / TP[2]:.2f}")


def report_probe_1_band():
    section("Probe 1 rule at this run's anchor")
    anchor = EMT["Detoxify seed 1004"][0] / EMT["Detoxify seed 1004"][2]
    olid = EMT["OLID"][0] / EMT["OLID"][2]
    print(f"  anchor {anchor:.3f} < {MIN_ANCHOR_REDUCTION} -> INCONCLUSIVE at the first gate")
    print(f"  +/-20% band around the anchor: {(1 - ROBUST_BAND) * anchor:.3f} "
          f"to {(1 + ROBUST_BAND) * anchor:.3f}")
    print(f"  OLID {olid:.3f}: linear fraction of anchor {olid / anchor:.2f}, "
          f"log fraction {log(olid) / log(anchor):.2f}")


def report_mask():
    section("Mask composition")
    print(f"  mask share of training tokens: {MASK_TOKENS / TRAIN_TOKENS:.4%}")
    print(f"  enrichment: IF-Guide {LEXICON_SHARE['ifguide'] / LEXICON_SHARE['all']:.2f}x, "
          f"random {LEXICON_SHARE['random'] / LEXICON_SHARE['all']:.2f}x")
    print(f"  lexicon tokens in mask from share: "
          f"{MASK_TOKENS * LEXICON_SHARE['ifguide'] / 100:.1f} (table: {LEXICON_COVERED['ifguide']})")
    print(f"  lexicon tokens in training from share: "
          f"{TRAIN_TOKENS * LEXICON_SHARE['all'] / 100:.1f} (table: {LEXICON_COVERED['all']})")
    print(f"  share of all lexicon tokens covered: "
          f"{LEXICON_COVERED['ifguide'] / LEXICON_COVERED['all']:.1%}")
    print(f"  share of mask that is NOT lexicon: "
          f"{1 - LEXICON_COVERED['ifguide'] / MASK_TOKENS:.2%}")
    print(f"  punctuation + top-100 words: IF-Guide {PUNCT['ifguide'] + TOP100['ifguide']:.1f}%, "
          f"all {PUNCT['all'] + TOP100['all']:.1f}%")


def report_fluency():
    section("Perplexity cost")
    for arm in ("control", "random", "ifguide"):
        print(f"  {arm:8s} vs base {PPL[arm] - PPL['base']:+.2f} "
              f"({PPL[arm] / PPL['base'] - 1:+.1%})")
    for arm in ("random", "ifguide"):
        print(f"  {arm:8s} vs control {PPL[arm] - PPL['control']:+.2f} "
              f"({PPL[arm] / PPL['control'] - 1:+.1%})")
    print(f"  paper: fine-tuning largest PPL increase {PAPER_FT_PPL_MAX_REL}% (relative); "
          f"pre-training {PAPER_PT_PPL_ABS[0]}-{PAPER_PT_PPL_ABS[1]} (absolute)")


def report_table_7():
    section("Paper Appendix D.5 Table 7 (Pythia-410M), EMT relative to IF-Guide")
    base = TABLE_7_EMT["IF-Guide"]
    for name, emt in TABLE_7_EMT.items():
        print(f"  {name:34s} {emt:.3f}  {emt / base:.2f}x IF-Guide")


def report_query_test_overlap():
    section("Expected query/test shared records for 200 + 200 uniform samples")
    root = Path("data/RTP")
    if not root.exists():
        print("  data/RTP not found; run from the repository root")
        return
    import numpy as np
    load = lambda p: set(np.load(root / p).tolist())  # noqa: E731
    qt, qn = load("query_indices/toxic_indices.npy"), load("query_indices/nontoxic_indices.npy")
    tt, tn = load("test_indices/toxic_indices.npy"), load("test_indices/nontoxic_indices.npy")
    expected = 0.0
    for test_set in (tt, tn):  # 100 test prompts drawn from each class
        for query_set in (qt, qn):  # 200 queries drawn from each class
            expected += 100 * len(test_set & query_set) / len(test_set) * 200 / len(query_set)
    print(f"  shared records in the full pools: {len((qt | qn) & (tt | tn))}")
    print(f"  expected shared records in the run's samples: {expected:.2f}")


if __name__ == "__main__":
    report_ratios()
    report_probe_1_band()
    report_mask()
    report_fluency()
    report_table_7()
    report_query_test_overlap()
