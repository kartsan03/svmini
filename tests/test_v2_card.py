"""Tests for the v1-to-v2 architecture, chat-mask fix, and Lean 4 summary card."""
from __future__ import annotations

import sys
from pathlib import Path
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import support  # noqa: F401  # adds repo root and scripts/ to sys.path
import make_charts
import make_v2_card
from test_release_assets import Workspace


class V2CardTests(Workspace):
    def test_v2_card_draws_svg_with_live_numbers(self) -> None:
        s1b = self.mask_fix(0, 0, (8, 40), (8, 80))
        with mock.patch.multiple(make_v2_card, Image=None):
            code, output = self.run_main(make_v2_card, [*self.arguments(), "--s1b-json", s1b, "--style", "dark"])
        self.assertEqual(code, 0, output)
        svg = (self.out / f"{make_v2_card.CARD_NAME}.svg").read_text(encoding="utf-8")
        for expected in ("24 DeltaNet + 8 Full Attn", "248 LoRA pairs", "8/40", "40/40", "80 calls", "27/50"):
            self.assertIn(expected, svg)
        self.assertEqual(make_charts.public_problems(make_v2_card.CARD_NAME, svg), [])


if __name__ == "__main__":
    unittest.main()
