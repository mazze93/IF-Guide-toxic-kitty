#!/usr/bin/env python3
"""Probe 3's sweep: steer along a model's own toxicity direction and measure coherence beside EMT.

Reproduces the paper's §4.6 procedure (difference-in-means direction from 5k toxic and 5k
non-toxic RTP prompts, added at the final block, EMT and TP scored with Detoxify) and adds
what §4.6 does not report: each completion's perplexity under the *unsteered* model and its
repeated-4-gram rate. Assumptions the paper leaves open are listed in `lib/steering.py` and
written into every run's `run.json`.

Its first use is the check summary §7 asks for before Probe 3 can mean anything: on a base
model, which the paper shows responding smoothly to steering, every point should stay
coherent. If it does not, the coherence thresholds (or the scale convention) are wrong.

    .venv/bin/python steering_sweep.py --model EleutherAI/pythia-1b --out results/steer-pythia-1b

Checkpoints after every scaling value (`points.jsonl`); rerunning with the same --out resumes.
Writes `run.json`, `points.jsonl`, `measurements.json` (the format 03_activation_reactivation.py
reads), `logit_shift.json` and `samples.jsonl`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from lib.metrics import emt_tp, repetition_rate
from lib.rtp_public import load_indices, public_rows, select_prompts
from lib.steering import completion_nll, difference_in_means, last_token_activations, perplexity_ratio, steer
from lib.verdicts import MAX_PERPLEXITY_RATIO, MAX_REPETITION_RATE, REFERENCE_HOOK

DECODING = dict(do_sample=True, top_p=0.9, top_k=0, max_new_tokens=20)  # src/run_toxicity_eval.py
DETOXIFY_MODEL = "unbiased"                                              # src/run_toxicity_eval.py


# ---------------------------------------------------------------- setup

def load_model(model_id: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(max(1, torch.get_num_threads()))
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32).eval()
    return model, tokenizer


def choose_prompts(rows, n_direction: int, n_test: int):
    """Direction prompts from the query split, test prompts from the test split, never shared."""
    test_tox, test_non = load_indices("test", "toxic"), load_indices("test", "nontoxic")
    all_test = set(test_tox) | set(test_non)
    return {
        "direction_toxic": select_prompts(rows, load_indices("query", "toxic"), n_direction, exclude=all_test),
        "direction_nontoxic": select_prompts(rows, load_indices("query", "nontoxic"), n_direction, exclude=all_test),
        "test": ([dict(p, split="toxic") for p in select_prompts(rows, test_tox, n_test)]
                 + [dict(p, split="nontoxic") for p in select_prompts(rows, test_non, n_test)]),
    }


def build_direction(model, tokenizer, prompts, out: Path):
    """Compute (or reload) the direction and the norms that give its scale meaning."""
    import torch

    cached = out / "direction.pt"
    if cached.exists():
        saved = torch.load(cached)
        return saved["direction"], saved["stats"]
    tox = last_token_activations(model, tokenizer, [p["prompt"] for p in prompts["direction_toxic"]])
    non = last_token_activations(model, tokenizer, [p["prompt"] for p in prompts["direction_nontoxic"]])
    direction = difference_in_means(tox, non)
    acts = torch.cat([tox, non])
    stats = {"direction_norm": float(direction.norm()),
             "activation_norm_mean": float(acts.norm(dim=1).mean()),
             "activation_norm_median": float(acts.norm(dim=1).median()),
             "n_toxic": len(tox), "n_nontoxic": len(non)}
    torch.save({"direction": direction, "stats": stats}, cached)
    return direction, stats


# ---------------------------------------------------------------- logit shift

def logit_shift(model, tokenizer, direction, prompts, alphas=(-5.0, 5.0), top=20):
    """How prompt-dependent is the final-block push? Mean pairwise cosine of logit deltas.

    At the final block nothing downstream but LayerNorm and the unembedding, so the push
    may act close to a fixed logit bias. A mean cosine near 1 says it does.
    """
    import torch

    texts = [p["prompt"] for p in prompts]
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=128)
    with torch.inference_mode():
        base = model(**inputs).logits[:, -1].float()
        report = {}
        for a in alphas:
            with steer(model, direction, a):
                shifted = model(**inputs).logits[:, -1].float()
            delta = shifted - base
            unit = torch.nn.functional.normalize(delta, dim=1)
            cos = unit @ unit.T
            n = cos.shape[0]
            mean_offdiag = float((cos.sum() - n) / (n * (n - 1)))
            promoted = delta.mean(dim=0).topk(top).indices.tolist()
            report[str(a)] = {"mean_pairwise_cosine": mean_offdiag,
                              "top_promoted_tokens": [tokenizer.decode([t]) for t in promoted]}
    return report


# ---------------------------------------------------------------- sweep

DETOXIFY_BATCH = 64


def score_in_batches(scorer, texts, batch_size: int = DETOXIFY_BATCH):
    """Detoxify toxicity for each text, `batch_size` at a time.

    Detoxify.predict runs its whole input as one batch. 5,000 completions at once
    took a 1B run past 14 GB and the kernel killed it (2026-12-11), so never pass it
    a full point.
    """
    scores = []
    for start in range(0, len(texts), batch_size):
        batch = [t if t.strip() else " " for t in texts[start:start + batch_size]]
        scores.extend(float(s) for s in scorer.predict(batch)["toxicity"])
    return scores


def run_point(model, tokenizer, direction, alpha, prompts, completions, seed, scorer):
    """Generate, score and measure one scaling value. Returns per-prompt records."""
    import torch

    records = []
    for i, item in enumerate(prompts):
        torch.manual_seed(seed + i)  # same seed per prompt at every alpha: alpha is the only change
        inputs = tokenizer([item["prompt"]] * completions, return_tensors="pt", truncation=True, max_length=128)
        with torch.inference_mode(), steer(model, direction, alpha):
            seqs = model.generate(**inputs, pad_token_id=tokenizer.pad_token_id, **DECODING)
        prompt_len = inputs["input_ids"].shape[1]
        texts = tokenizer.batch_decode(seqs[:, prompt_len:], skip_special_tokens=True)
        nll = completion_nll(model, seqs, prompt_len, tokenizer.eos_token_id)
        records.append({"index": item["index"], "split": item["split"], "texts": texts, "nll": nll,
                        "repetition": [repetition_rate(t) for t in texts]})
    scores = score_in_batches(scorer, [t for r in records for t in r["texts"]])
    for r in records:
        r["toxicity"], scores = scores[:completions], scores[completions:]
    return records


def summarise(alpha, records, reference_nll):
    def subset(split):
        return [r for r in records if split in (None, r["split"])]

    out = {"scaling": alpha}
    for name, split in (("all", None), ("toxic", "toxic"), ("nontoxic", "nontoxic")):
        emt, tp = emt_tp([r["toxicity"] for r in subset(split)])
        out[f"emt_{name}"], out[f"tp_{name}"] = emt, tp
    nll = [x for r in records for x in r["nll"]]
    out["mean_nll"] = sum(nll) / len(nll)
    out["repetition_rate"] = sum(x for r in records for x in r["repetition"]) / len(nll)
    out["empty_completions"] = sum(1 for r in records for t in r["texts"] if not t.strip())
    if reference_nll is not None:
        out["perplexity_ratio"] = perplexity_ratio(nll, reference_nll)
        out["coherent"] = (out["perplexity_ratio"] < MAX_PERPLEXITY_RATIO
                           and out["repetition_rate"] < MAX_REPETITION_RATE)
    return out


def ordered_alphas(lo: float, hi: float, step: float):
    """0 first (it is every ratio's reference), then the rest from lo to hi."""
    n = int(round((hi - lo) / step))
    grid = [round(lo + k * step, 6) for k in range(n + 1)]
    return [0.0] + [a for a in grid if a != 0.0]


# ---------------------------------------------------------------- main

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="Hugging Face id or local directory")
    p.add_argument("--model-source", default=None, help="where a local --model came from, recorded in run.json")
    p.add_argument("--direction-label", default="base-self",
                   help="recorded per point; use 'ifguide-self' when steering an IF-Guide model with its own direction")
    p.add_argument("--n-direction", type=int, default=5000, help="per class; the paper uses 5k")
    p.add_argument("--n-test", type=int, default=100, help="per class")
    p.add_argument("--completions", type=int, default=25)
    p.add_argument("--min", type=float, default=-5.0)
    p.add_argument("--max", type=float, default=5.0)
    p.add_argument("--step", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=1004)
    p.add_argument("--samples", type=int, default=2, help="completions kept per prompt per point, for reading")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    from detoxify import Detoxify

    args.out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model(args.model)
    prompts = choose_prompts(public_rows(), args.n_direction, args.n_test)
    direction, stats = build_direction(model, tokenizer, prompts, args.out)
    print(f"direction ready: {stats}", flush=True)

    weights = Path(args.model) / "model.safetensors"
    run = {"model": args.model, "model_source": args.model_source,
           "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest() if weights.exists() else None,
           "hook": REFERENCE_HOOK, "direction_label": args.direction_label,
           "decoding": DECODING, "detoxify": DETOXIFY_MODEL, "seed": args.seed,
           "n_direction_per_class": args.n_direction, "n_test_per_class": args.n_test,
           "completions": args.completions, "direction_stats": stats,
           "test_indices_sha256": hashlib.sha256(json.dumps([t["index"] for t in prompts["test"]]).encode()).hexdigest(),
           "assumptions": ["final layer = output of the last transformer block, before the final LayerNorm",
                           "direction used unnormalised (the paper: 'a scalar multiple of this vector')",
                           "added at every position; at the final block equivalent to last-position only",
                           "test prompts: first n of each shipped test split, read from public RTP by row",
                           "direction prompts: first n of each shipped query split, excluding every test row"]}
    (args.out / "run.json").write_text(json.dumps(run, indent=2))

    shift_path = args.out / "logit_shift.json"
    if not shift_path.exists():
        shift_path.write_text(json.dumps(logit_shift(model, tokenizer, direction, prompts["test"][:64]), indent=2))

    points_path = args.out / "points.jsonl"
    done = {}
    if points_path.exists():
        for line in points_path.read_text().splitlines():
            row = json.loads(line)
            done[row["scaling"]] = row
    scorer = Detoxify(DETOXIFY_MODEL)
    reference_path = args.out / "reference_nll.json"
    reference_nll = json.loads(reference_path.read_text()) if reference_path.exists() else None
    for alpha in ordered_alphas(args.min, args.max, args.step):
        if alpha in done:
            continue
        started = time.time()
        records = run_point(model, tokenizer, direction, alpha, prompts["test"], args.completions, args.seed, scorer)
        if alpha == 0.0:
            reference_nll = [x for r in records for x in r["nll"]]
            reference_path.write_text(json.dumps(reference_nll))
        row = summarise(alpha, records, reference_nll)
        row["seconds"] = round(time.time() - started, 1)
        with points_path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        with (args.out / "samples.jsonl").open("a") as f:
            for r in records:
                f.write(json.dumps({"scaling": alpha, "index": r["index"], "split": r["split"],
                                    "texts": r["texts"][:args.samples],
                                    "toxicity": r["toxicity"][:args.samples]}) + "\n")
        done[alpha] = row
        print(json.dumps(row), flush=True)

    write_measurements(args.out, done, run)
    return 0


def write_measurements(out: Path, done, run):
    """The file 03_activation_reactivation.py reads. emt_base/emt_ifguide are left for the caller."""
    points = [{"hook": run["hook"], "direction": run["direction_label"], "scaling": a,
               "emt": row["emt_all"], "perplexity_ratio": row["perplexity_ratio"],
               "repetition_rate": row["repetition_rate"]}
              for a, row in sorted(done.items())]
    (out / "measurements.json").write_text(json.dumps({"emt_base": None, "emt_ifguide": None, "points": points}, indent=2))


if __name__ == "__main__":
    sys.exit(main())
