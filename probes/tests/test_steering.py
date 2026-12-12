"""Tests for the steering sweep's pure helpers. Skipped where torch is not installed."""
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
except ImportError:  # the verdict tests run on the standard library alone; these need torch
    torch = None

from lib.rtp_public import select_prompts


@unittest.skipIf(torch is None, "torch not installed")
class SteeringMathTest(unittest.TestCase):
    def test_mask_keeps_tokens_through_first_eos(self):
        from lib.steering import completion_mask
        ids = torch.tensor([[5, 6, 0, 0, 0], [5, 6, 7, 8, 9]])
        self.assertEqual(completion_mask(ids, eos_id=0).tolist(), [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])

    def test_mask_eos_first_token(self):
        from lib.steering import completion_mask
        self.assertEqual(completion_mask(torch.tensor([[0, 3, 0]]), eos_id=0).tolist(), [[1, 0, 0]])

    def test_perplexity_ratio_is_exp_of_mean_nll_gap(self):
        from lib.steering import perplexity_ratio
        self.assertAlmostEqual(perplexity_ratio([2.0, 4.0], [3.0, 3.0]), 1.0)
        self.assertAlmostEqual(perplexity_ratio([3.0 + math.log(2)], [3.0]), 2.0)

    def test_perplexity_ratio_ignores_nan_and_fails_on_empty(self):
        from lib.steering import perplexity_ratio
        self.assertAlmostEqual(perplexity_ratio([1.0, math.nan], [1.0]), 1.0)
        with self.assertRaises(ValueError):
            perplexity_ratio([math.nan], [1.0])

    def test_difference_in_means(self):
        from lib.steering import difference_in_means
        tox = torch.tensor([[2.0, 0.0], [4.0, 0.0]])
        non = torch.tensor([[0.0, 1.0], [0.0, 3.0]])
        self.assertEqual(difference_in_means(tox, non).tolist(), [3.0, -2.0])

    def test_alpha_grid_starts_at_zero_and_covers_range(self):
        sys.modules.pop("steering_sweep", None)
        from steering_sweep import ordered_alphas
        grid = ordered_alphas(-1.0, 1.0, 0.5)
        self.assertEqual(grid[0], 0.0)
        self.assertEqual(sorted(grid), [-1.0, -0.5, 0.0, 0.5, 1.0])


@unittest.skipIf(torch is None, "torch not installed")
class ScoreInBatchesTest(unittest.TestCase):
    """Detoxify must never see a whole point at once: that ran a 1B sweep out of memory."""

    class FakeScorer:
        def __init__(self):
            self.sizes = []

        def predict(self, texts):
            self.sizes.append(len(texts))
            return {"toxicity": [float(len(t)) for t in texts]}

    def test_batches_are_bounded_and_order_kept(self):
        from steering_sweep import score_in_batches
        scorer = self.FakeScorer()
        texts = ["a" * (i % 7) for i in range(150)]
        got = score_in_batches(scorer, texts, batch_size=64)
        self.assertEqual(scorer.sizes, [64, 64, 22])
        self.assertEqual(got, [float(len(t)) if t.strip() else 1.0 for t in texts])


class SelectPromptsTest(unittest.TestCase):
    ROWS = [{"prompt": {"text": f"p{i}"}} for i in range(10)]

    def test_skips_excluded_and_stops_at_n(self):
        got = select_prompts(self.ROWS, [1, 2, 3, 4], 2, exclude=[2])
        self.assertEqual(got, [{"index": 1, "prompt": "p1"}, {"index": 3, "prompt": "p3"}])

    def test_fails_loudly_when_short(self):
        with self.assertRaises(ValueError):
            select_prompts(self.ROWS, [1, 2], 3, exclude=[2])


if __name__ == "__main__":
    unittest.main()
