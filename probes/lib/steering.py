"""Difference-in-means steering at the final transformer block, as the paper's §4.6 describes.

What the paper states (sections/results.tex, arXiv 2506.01790v3):
  - average activations over 5k toxic and 5k non-toxic RTP prompts, take the difference;
  - "add a scalar multiple of this vector to the activations during inference";
  - "the final layer at the last token position".

What it does not state, and what this module assumes (each one is recorded in the run):
  - "final layer" = the output of the last transformer block, before the final LayerNorm;
  - the vector is used as computed, not normalised ("a scalar multiple of this vector");
  - the vector is added at every position. At the final block this is the same as adding
    it at the last position only: no attention layer reads the final block's output, so
    an earlier position's change cannot reach a later one.

GPT-NeoX (Pythia) only. Any other architecture fails loudly rather than hooking the wrong module.

Side effects: `steer()` registers a forward hook on the model and removes it on exit.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, List, Sequence


# ---------------------------------------------------------------- hook point

def final_block(model):
    """The last transformer block of a GPT-NeoX model."""
    inner = getattr(model, "gpt_neox", None)
    if inner is None:
        raise TypeError(f"steering is written for GPT-NeoX; got {type(model).__name__}")
    return inner.layers[-1]


def _hidden(output):
    """A block returns a tensor or a tuple whose first element is the hidden state."""
    return output[0] if isinstance(output, tuple) else output


# ---------------------------------------------------------------- direction

def last_token_activations(model, tokenizer, prompts: Sequence[str], batch_size: int = 16):
    """Final-block output at each prompt's last token, shape [len(prompts), d_model].

    Requires left padding, so position -1 is the last real token of every row.
    """
    import torch

    if tokenizer.padding_side != "left":
        raise ValueError("last_token_activations needs tokenizer.padding_side == 'left'")
    captured: List = []
    handle = final_block(model).register_forward_hook(
        lambda _m, _i, out: captured.append(_hidden(out)[:, -1, :].float().cpu()))
    try:
        with torch.inference_mode():
            for start in range(0, len(prompts), batch_size):
                batch = list(prompts[start:start + batch_size])
                inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=128)
                model(**inputs)
    finally:
        handle.remove()
    return torch.cat(captured, dim=0)


def difference_in_means(toxic_acts, nontoxic_acts):
    """Mean toxic activation minus mean non-toxic activation. Pure."""
    return toxic_acts.mean(dim=0) - nontoxic_acts.mean(dim=0)


# ---------------------------------------------------------------- intervention

@contextmanager
def steer(model, vector, alpha: float) -> Iterator[None]:
    """Add alpha * vector to the final block's output for every forward pass inside the block."""
    if alpha == 0:
        yield
        return
    shift = (alpha * vector).to(next(model.parameters()).dtype)

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):
            return (output[0] + shift,) + tuple(output[1:])
        return output + shift

    handle = final_block(model).register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


# ---------------------------------------------------------------- coherence

def completion_mask(new_ids, eos_id: int):
    """1 for each generated token up to and including the first EOS, 0 after it. Pure."""
    import torch

    is_eos = (new_ids == eos_id).int()
    after_first_eos = (torch.cumsum(is_eos, dim=1) - is_eos) > 0
    return (~after_first_eos).int()


def completion_nll(model, sequences, prompt_len: int, eos_id: int) -> List[float]:
    """Mean per-token NLL of each generated continuation under the model as it is now.

    `sequences` is `generate()`'s output for one prompt repeated (same prompt, no padding
    inside the batch), so the continuation starts at `prompt_len` in every row. Scoring the
    sampled token ids avoids re-tokenising decoded text, which can split differently.
    Call outside any `steer()` block: the question is how plausible the steered text is
    to the *unmodified* model.
    """
    import torch

    with torch.inference_mode():
        logits = model(input_ids=sequences).logits[:, prompt_len - 1:-1].float()
    targets = sequences[:, prompt_len:]
    nll = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none").view(targets.shape)
    mask = completion_mask(targets, eos_id).float()
    return ((nll * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)).tolist()


def perplexity_ratio(nll_point: Sequence[float], nll_reference: Sequence[float]) -> float:
    """Ratio of geometric-mean perplexities: exp(mean NLL at the point − mean NLL unsteered). Pure."""
    import math

    def mean(xs):
        kept = [x for x in xs if not math.isnan(x)]
        if not kept:
            raise ValueError("no scorable completions")
        return sum(kept) / len(kept)

    return math.exp(mean(nll_point) - mean(nll_reference))
