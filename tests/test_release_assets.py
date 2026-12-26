"""Release assets show saved scores only, keep the two tracks apart, and never carry a banned name."""
from __future__ import annotations

import contextlib
import copy
import csv
from functools import lru_cache
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import xml.etree.ElementTree as ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for `python3 -m unittest tests/test_release_assets.py`

from support import REPO_ROOT, needs_sources

import build_release_card
from eval_track2_search import summarize as summarize_search
import hygiene_check
import make_charts
from make_charts import Rate, Refused
import package_release_dataset
import render_demo_video

from svmini.constants import DELTANET_LAYERS, EXPECTED_LORA_PAIR_COUNT, LORA_TARGET_MODULES
from svmini.eval_engine import EvalConfig, load_frozen, summarize
from svmini.prover import TRACE_SCHEMA, FileResult, HoleResult

HAVE_PILLOW = importlib.util.find_spec("PIL") is not None
needs_pillow = unittest.skipUnless(HAVE_PILLOW, "Pillow is not installed")
OWN_FILES = (
    "scripts/make_charts.py", "scripts/render_demo_video.py", "scripts/build_release_card.py", "scripts/package_release_dataset.py",
    "tests/test_release_assets.py",
)
# Every banned word is assembled at run time, so that this file passes the scan itself.
WORDS = {
    "legacy project name": "6f70656e70726f746f", "other fine-tune name": "50426c6f6f6d", "reserved name": "536f6c",
    "tagged person": "40746f6c79", "name of a tool": "436861744750542d35", "authorship note": "4149",
    "claim to be the first": "6669727374206d6f64656c20666f7220526174746c65",
}
WORDS = {rule: bytes.fromhex(word).decode() for rule, word in WORDS.items()}
GGUF_SHA = "3f" * 32
GGUF_BYTES = 2_874_113_984


# ---- inputs, made by the code that makes the real ones


def scored_run(folder: str, passed: dict[str, int], *, thinking: str = "none", always: tuple[str, ...] = (), **run: object) -> dict:
    """A run of `recompute_scores.py` in which `passed[benchmark]` tasks pass, and two of three of them at the first attempt."""
    entry = {"folder": folder, "title": folder, "benchmarks": {}}
    for name, count in passed.items():
        frozen = load_frozen(name)
        config = EvalConfig(**{"model": "Qwen/Qwen3.5-4B", "model_label": folder, "thinking_mode": thinking} | run)
        config = config.for_lean() if name == "lean_50" else config
        rows = [row for row in frozen.rows if frozen.scoring(row) != "rattle_build"]
        random.Random(7).shuffle(rows)
        rows.sort(key=lambda row: row["id"] not in always)
        if count > len(rows):
            raise ValueError(f"{name} has {len(rows)} tasks that can be scored")
        place = {row["id"]: number for number, row in enumerate(rows)}
        records = []
        for row in frozen.rows:
            number = place.get(row["id"])
            solved = number is not None and number < count
            first = solved and (number % 3 != 2 or row["id"] in always)
            status = "requires_rattle_build" if number is None else "accepted" if first else "refused"
            answer = {"status": status, "had_misused_first_of": False, "think_forced": False}
            again = config.repair_turns and status == "refused"
            record = {"id": row["id"], "group": frozen.group(row), "n": config.n, "repair_turns": config.repair_turns}
            record |= {f"attempt1_{key}": value for key, value in answer.items()}
            record |= {"attempt2_status": ("accepted" if solved else "refused") if again else None}
            record |= {"attempt2_had_misused_first_of": False, "attempt2_think_forced": False}
            if config.n > 1:
                later = answer | {"status": "accepted" if solved else "refused"}
                record["samples"] = [answer] + [later] * (config.n - 1)
            records.append(record)
        entry["benchmarks"][name] = {"run": config.provenance(frozen), "scores": summarize(name, records)}
    return entry


def scores_json(strict: int = 38, always: tuple[str, ...] = ("rat-sdk/curve/long_division",)) -> dict:
    return json.loads(_scores_text(strict, always))


@lru_cache(maxsize=None)
def _scores_text(strict: int, always: tuple[str, ...]) -> str:
    return json.dumps({"problems": [], "runs": [
        scored_run("base", {"proofbench_strict": 4, "dev_150": 9, "rattlebench_1000": 71, "rat_sdk": 1, "lean_50": 11}),
        scored_run("v1", {"proofbench_strict": 7, "rattlebench_1000": 96, "rat_sdk": 1, "lean_50": 24}),
        scored_run("v2_s2_nothink", {"dev_150": 31}),
        scored_run("v2_s2_think", {"dev_150": 28}, thinking="think"),
        scored_run("v2_s3_r1", {"dev_150": 38}),
        scored_run("v2_s3_r2", {"dev_150": 43}),
        scored_run("v2_s3_r3", {"dev_150": 46}),
        scored_run("v2", {"proofbench_strict": strict, "rattlebench_1000": 437, "rat_sdk": 9, "lean_50": 27}, always=always),
        scored_run("v2_fp16", {"dev_150": 46}),
        scored_run("v2-Q4_K_M-imatrix", {"dev_150": 44}),
        scored_run("v2-Q4_K_M-deltanet-q6k-imatrix", {"dev_150": 45}),
    ]})


EXTRA = "Qwen4-35B-A3B"
EXTRA_FLAG = ["--extra-baseline", f"{EXTRA}=runs/eval/qwen4_35ba3b"]
EXTRA_REVISION = "5e" * 20
EXTRA_SCORES = {"proofbench_strict": 22, "rattlebench_1000": 213, "rat_sdk": 4, "lean_50": 31}


def with_extra(strict: int = 38, passed: dict[str, int] = EXTRA_SCORES, folder: str = "qwen4_35ba3b", **run: object) -> dict:
    """The usual runs, and one of another model."""
    scores = scores_json(strict)
    scores["runs"].append(scored_run(folder, passed, **{"model": f"Qwen/{EXTRA}", "revision": EXTRA_REVISION} | run))
    return scores


def search_json(solved: int = 61, backend: str = "llama-server", tasks: int = 100) -> dict:
    ids = [row["id"] for row in load_frozen("proofbench_strict").rows][:tasks]
    records = [
        {
            "id": key, "module": key.split("-")[0], "solved": place < solved, "solved_via_decomposition": place % 4 == 0,
            "antt_checks_used": 5 + place % 60, "model_calls": 9, "elapsed_s": 41.5, "max_depth_reached": 2, "peak_rss_mb": 3300.0,
        }
        for place, key in enumerate(ids)
    ]
    run = {"model_label": "v2_q4", "backend": backend, "search": {"max_checks": 64}, "counts_the_model_server": True}
    return summarize_search(records, run, {key: "accepted" for key in ids[:solved]}, 100)


def manifest_json(save_dtype: str = "float16") -> dict:
    name = "SVMini-4B-v2-Q4_K_M-imatrix.gguf"
    merge = {
        "merge_dtype": "float32", "save_dtype": save_dtype, "merged_pairs": EXPECTED_LORA_PAIR_COUNT, "adapter_sha256": "a7" * 32,
        "target_weight_elements_changed": 1_913_000_000,
    }
    return {
        "schema": "svmini.freeze_manifest.v1", "name": "SVMini-4B-v2", "frozen_at": "2026-12-27 09:30 UTC", "gguf": {name: {}},
        "base_model": {"id": "Qwen/Qwen3.5-4B", "revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"},
        "files": [{"name": name, "bytes": GGUF_BYTES, "sha256": GGUF_SHA}],
        "merged": {"lora_weights": EXPECTED_LORA_PAIR_COUNT, "fp32_state_tensors": len(DELTANET_LAYERS), "merge_report": merge},
    }


def report_json() -> dict:
    cpu = {"threads": 8, "peak_rss_gb": 3.412, "tg128_tokens_per_second": 11.37}
    return {"variants": [{"variant": "Q4_K_M-imatrix", "sha256": GGUF_SHA, "bytes": GGUF_BYTES, "cpu": cpu}]}


def write_proofbench(folder: Path, first: int = 26, final: int = 35) -> Path:
    """The per-task table of the study, in which the four hard tasks are missed by all."""
    ids = [row["id"] for row in load_frozen("proofbench_strict").rows]
    hard = {"List-273", "List-278", "List-285", "List-288"}
    ids.sort(key=lambda key: key in hard)
    (folder / "study").mkdir(parents=True)
    with open(folder / "study" / "paired.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["task", "astra_first", "astra_final", "luna_first", "luna_final"])
        for place, key in enumerate(ids):
            writer.writerow([key, "refused" if key in hard else "pass", "pass", *("pass" if place < n else "refused" for n in (first, final))])
    return folder


def trace_json() -> dict:
    """A run of `svmini prove` on two holes, of which the second is split in two."""
    def event(kind: str, t: float, checks: int, **fields) -> dict:
        return {"event": kind, "t": t, "checks": checks} | fields

    top, left, right = ({"depth": depth, "hole": hole} for depth, hole in ((0, "?"), (1, "?h1"), (1, "?h2")))
    term, split = "omega only (one, two, three)", "div-eq_of_lt-le d ?h1 ?h2"
    first = [
        event("goal", 1.3, 1, goal="q₁ * d + r₁ ≡ a * h", text="  ⊢ q₁ * d + r₁ ≡ a * h"),
        event("asked", 9.0, 1, **top, split=False, repair=0, answers=1),
        event("closed", 10.2, 2, **top, term=term, repair=0),
        event("hole_done", 10.2, 2, with_server=True, solved=True, reason="closed", elapsed_s=10.2, peak_rss_mb=3400.0),
    ]
    second = [
        event("goal", 1.2, 1, goal="x / d ≡ q", text="  ⊢ x / d ≡ q"),
        event("asked", 8.0, 1, **top, split=False, repair=0, answers=2),
        event("refused", 9.1, 2, **top, status="refused", error="TacticRefused", holes=[], term="omega only is", repair=0),
        event("rejected", 9.1, 2, **top, reason="duplicate", term="omega only is"),
        event("asked", 16.0, 2, **top, split=True, repair=0, answers=1),
        event("decompose", 17.1, 3, **top, holes=["?h1", "?h2"], term=split, repair=0),
        event("subhole", 17.1, 3, **left, goal="q * d ≤ x", last=False),
        event("asked", 22.0, 3, **left, split=False, repair=0, answers=1),
        event("closed", 23.1, 4, **left, term="omega only is", repair=0),
        event("subhole_closed", 23.1, 4, **left, term="div-eq_of_lt-le d (omega only is) ?h2", last=False),
        event("subhole", 23.1, 4, **right, goal="x < (q + 1) * d", last=True),
        event("asked", 29.0, 4, **right, split=False, repair=0, answers=1),
        event("closed", 30.4, 5, **right, term="omega only (is, under)", repair=0),
        event("subhole_closed", 30.4, 5, **right, term="div-eq_of_lt-le d (omega only is) (omega only (is, under))", last=True),
        event("hole_done", 30.4, 5, with_server=True, solved=True, reason="closed", elapsed_s=30.4, peak_rss_mb=3494.0),
    ]
    holes = [
        {
            "task_id": name, "solved": True, "proof": proof, "reason": "closed", "goal": "", "antt_checks_used": trace[-1]["checks"],
            "model_calls": 2, "solved_via_decomposition": len(trace) > 4, "max_depth_reached": 0, "elapsed_s": trace[-1]["t"],
            "peak_rss_mb": 3494.0, "trace": trace,
        }
        for name, proof, trace in (("long_division:11", term, first), ("is_quotient:14", split, second))
    ]
    return {
        "schema": TRACE_SCHEMA, "file": "Lib.antt", "verified": True, "status": "accepted", "holes": holes, "antt_checks_used": 8,
        "model_calls": 4, "elapsed_s": 41.9, "peak_rss_mb": 3494.0, "peak_rss_includes_server": True, "error": "", "config": {},
    }


class Workspace(unittest.TestCase):
    """A folder with one set of inputs. `run_main` calls a script as the command line does."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.out = self.folder / "out"

    def clear_proofbench_dir(self) -> None:
        """Without the default of `--proofbench-dir`, which the shell of a developer may set."""
        patch = mock.patch.dict(os.environ)
        patch.start()
        self.addCleanup(patch.stop)
        os.environ.pop("SVMINI_PROOFBENCH_DIR", None)

    def rerun_configs(self) -> list[tuple[Path, bool]]:
        """The config of the rerun of v1, and one that also trains the DeltaNet mixers. True if the gain is not the mask alone."""
        config = json.loads(make_charts.S1B_CONFIG.read_text(encoding="utf-8"))
        wider = self.save("s1b_config.json", config | {"target_modules": list(LORA_TARGET_MODULES)})
        return [(make_charts.S1B_CONFIG, False), (wider, True)]

    def save(self, name: str, value: object) -> Path:
        path = self.folder / name
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def arguments(self, *, strict: int = 38, search: int | None = 61, published: bool = True, weights: bool = True, scores: dict | None = None,
                  always: tuple[str, ...] = ("rat-sdk/curve/long_division",)) -> list[str]:
        found = ["--scores-json", self.save("scores.json", scores or scores_json(strict, always)), "--out-dir", self.out]
        if search is not None:
            found += ["--track2-json", self.save("track2.json", search_json(search))]
        if published:
            if not (self.folder / "study").exists():
                write_proofbench(self.folder)
            found += ["--proofbench-dir", self.folder]
        if weights:
            found += ["--freeze-manifest", self.save("manifest.json", manifest_json()), "--gguf-report", self.save("report.json", report_json())]
        return [str(item) for item in found]

    def run_main(self, module, arguments: list) -> tuple[int, str]:
        """The exit code, and what was printed."""
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            code = module.main([str(item) for item in arguments])
        return code, output.getvalue()

    def inputs(self, **options) -> make_charts.Inputs:
        parser = make_charts.argparse.ArgumentParser()
        make_charts.add_input_arguments(parser)
        extra = options.pop("extra", [])
        return make_charts.load_inputs(parser.parse_args([*self.arguments(**options), *map(str, extra)]))

    def mask_fix(self, buggy: int = 0, fixed: int = 29, tasks: tuple[int, int] | None = None, calls: tuple[int, int] = (9, 77)) -> Path:
        """The scores of the tool tasks. With `tasks`, also in how many of them a call was valid, and how many calls were."""
        records = [{"id": f"tool-{number}", "passed": number < buggy} for number in range(40)]
        data = {"buggy_mask": records, "fixed_mask": {"passed": fixed, "total": 40}}
        if tasks:
            data["tasks_with_valid_call"] = {key: {"passed": count, "total": 40} for key, count in zip(data, tasks)}
            data["valid_calls"] = dict(zip(("buggy_mask", "fixed_mask"), calls))
        return self.save("s1b.json", data)


# ---- charts


def draw(name: str, inputs: make_charts.Inputs, style: str = "light") -> make_charts.Canvas | None:
    return make_charts.FIGURES[name](inputs, make_charts.STYLES[style], make_charts.Fonts())


def texts(canvas: make_charts.Canvas) -> list[dict]:
    return [shape for kind, shape in canvas.shapes if kind == "text"]


class ChartFileTests(Workspace):
    SIZES = {"hero_proofbench": (1600, 900), "s3_trajectory": (1600, 1000), "solana_and_lean": (1600, 900)}

    def check_svg(self, name: str) -> None:
        root = ElementTree.parse(self.out / f"{name}.svg").getroot()
        self.assertEqual((int(root.get("width")), int(root.get("height"))), self.SIZES[name])
        self.assertGreater(len(root.findall("{http://www.w3.org/2000/svg}text")), 15)
        self.assertGreater(len(root), 30)

    def test_all_figures_without_pillow_are_valid_svg(self) -> None:
        with mock.patch.multiple(make_charts, Image=None, ImageDraw=None, ImageFont=None):
            code, output = self.run_main(make_charts, [*self.arguments(), "--s1b-json", self.mask_fix()])
        self.assertEqual(code, 0, output)
        self.assertIn("Pillow is not installed", output)
        self.assertEqual({path.name for path in self.out.iterdir()}, {f"{name}.svg" for name in self.SIZES})
        for name in self.SIZES:
            self.check_svg(name)

    @needs_pillow
    def test_all_figures_as_png_at_twice_the_size(self) -> None:
        from PIL import Image

        code, output = self.run_main(make_charts, [*self.arguments(), "--s1b-json", self.mask_fix(), "--style", "dark"])
        self.assertEqual(code, 0, output)
        for name, (width, height) in self.SIZES.items():
            self.check_svg(name)
            data = (self.out / f"{name}.png").read_bytes()
            self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", data[16:24]), (2 * width, 2 * height))
            with Image.open(self.out / f"{name}.png") as image:
                self.assertEqual(round(image.info["dpi"][0]), 144)
                small = image.convert("RGB").resize((160, 90), Image.Resampling.NEAREST)
            seen = [color for _, color in small.getcolors(160 * 90)]
            self.assertIn(tuple(bytes.fromhex(make_charts.DARK["ground"][1:])), seen)
            self.assertIn(tuple(bytes.fromhex(make_charts.DARK["v2"][1:])), seen)

    def test_nothing_is_written_when_the_words_are_refused(self) -> None:
        with mock.patch.object(make_charts, "MODEL", WORDS["reserved name"]):
            code, output = self.run_main(make_charts, self.arguments())
        self.assertEqual(code, 2)
        self.assertIn("reserved name", output)
        self.assertFalse(self.out.exists())


class HeroTests(Workspace):
    def test_the_search_has_a_panel_of_its_own_right_of_a_divider(self) -> None:
        canvas = draw("hero_proofbench", self.inputs())
        dividers = [s["points"][0][0] for kind, s in canvas.shapes if kind == "line" and s["points"][0][0] == s["points"][1][0]]
        self.assertEqual(len(dividers), 1)
        body = [shape for shape in texts(canvas) if shape["y"] > 200]
        left = [shape["text"] for shape in body if shape["x"] < dividers[0]]
        right = [shape["text"] for shape in body if shape["x"] > dividers[0]]
        for text in ("ProofBench Track 1 · Exact 1+1 Strict Protocol", "SVMini-4B v2 (Strict)", "GPT-5.6 Luna", "SVMini-4B v1", "Qwen3.5-4B Base"):
            self.assertIn(text, left)
        self.assertEqual([text for text in left if text.isdigit()], ["7", "4", "35", "38"])
        self.assertIn("Separate protocol · local CPU search ≤64 checks", right)
        self.assertIn("SVMini-4B v2 + svmini prove (CPU)", right)
        self.assertEqual([text for text in right if text.isdigit()], ["61"])
        self.assertFalse([text for text in right if "Luna" in text or "Strict" in text])
        self.assertEqual("2.9 GB GGUF · 3.4 GB RAM · CPU only · no teacher model", " · ".join(text for text in right if " · " in text and "≤" not in text))
        for kind, shape in canvas.shapes:  # no shape reaches over the divider
            if kind == "rect":
                self.assertTrue(shape["x"] + shape["w"] < dividers[0] or shape["x"] > dividers[0])

    def test_only_the_strict_score_of_v2_has_the_accent_colour(self) -> None:
        bars = [shape for kind, shape in draw("hero_proofbench", self.inputs()).shapes if kind == "rect"]
        accent = [shape for shape in bars if shape["color"] == make_charts.LIGHT["v2"]]
        full = next(shape["w"] for shape in bars if shape["bar"])
        self.assertEqual(len(accent), 1)
        self.assertAlmostEqual(accent[0]["w"] / full, 0.38)

    def test_only_scenario_a_names_the_baseline_in_the_title(self) -> None:
        for strict, named in ((36, True), (35, False), (31, False)):
            title = max(texts(draw("hero_proofbench", self.inputs(strict=strict)))[:2], key=lambda shape: shape["size"])["text"]
            self.assertIn(str(strict), title)
            self.assertEqual("Luna" in title, named, title)

    def test_what_was_not_measured_is_not_shown(self) -> None:
        self.clear_proofbench_dir()
        scores = scores_json()
        scores["runs"] = [run for run in scores["runs"] if run["folder"] == "v2"]
        inputs = self.inputs(scores=scores, search=None, published=False, weights=False)
        words = draw("hero_proofbench", inputs).words()
        for absent in ("Luna", "v1", "Base", "Separate protocol", "GGUF", "RAM"):
            self.assertNotIn(absent, words)
        self.assertEqual(len(make_charts.notes_on(inputs)), 5)
        scores["runs"][0]["benchmarks"].pop("proofbench_strict")
        self.assertIsNone(draw("hero_proofbench", self.inputs(scores=scores, search=None, published=False)))


class OtherFigureTests(Workspace):
    def test_trajectory(self) -> None:
        canvas = draw("s3_trajectory", self.inputs())
        words = [shape["text"] for shape in texts(canvas)]
        stages = ["Base", "S2 SFT", "S3 Round 1", "S3 Round 2", "S3 Round 3"]
        self.assertEqual([word for word in words if word in stages], stages)
        self.assertNotIn("+DPO", words)
        for text in ("no-think", "<think>", "FP16", "Q4_K_M + imatrix", "DeltaNet hybrid", "−2.2 points", "accepted after 1+1 · base 7% → v1 10% → v2 44%"):
            self.assertIn(text, words)
        self.assertNotIn("BF16", canvas.words())
        domains = set(scores_json()["runs"][7]["benchmarks"]["rattlebench_1000"]["scores"]["by_group"])
        self.assertEqual(len(domains), 15)
        self.assertLessEqual(domains, set(words))

    def test_quantized_files_are_compared_with_the_format_that_was_saved(self) -> None:
        def panel(**passed: int) -> list[dict]:
            scores = scores_json()
            runs = [scored_run(folder, {"dev_150": count}) for folder, count in passed.items()]
            scores["runs"] = [run for run in scores["runs"] if run["folder"] in ("base", "v2")] + runs
            return [shape for shape in texts(draw("s3_trajectory", self.inputs(scores=scores))) if shape["x"] < 850 and shape["y"] > 690]

        everything = panel(v2_fp16=46, v2_bf16=45, v2_q4_k_m_imatrix=40, v2_q4_k_m_deltanet_q6k_imatrix=44, v2_q5_k_m_imatrix=46)
        self.assertEqual([shape["text"] for shape in everything if not shape["text"].endswith("%")], [
            "FP16", "BF16", "−1.1 points", "Q4_K_M + imatrix", "−6.7 points", "DeltaNet hybrid", "−2.2 points", "Q5_K_M + imatrix", "+0.0 points",
        ])
        self.assertLess(max(shape["y"] for shape in everything), 960)
        words = [shape["text"] for shape in panel(v2_bf16=45, v2_q5_k_m_imatrix=46)]
        self.assertEqual(words, ["BF16", "50.0%", "Q5_K_M + imatrix", "+1.1 points", "51.1%"])
        for passed in ({"v2_fp16": 46, "v2_bf16": 45}, {"v2_q4_k_m_imatrix": 40, "v2_q5_k_m_imatrix": 46}):
            self.assertEqual([shape["text"] for shape in panel(**passed)], ["Not measured yet"])

    def test_a_stage_that_was_not_run_is_named_as_missing(self) -> None:
        scores = scores_json()
        scores["runs"] = [run for run in scores["runs"] if run["folder"] in ("base", "v2")]
        words = draw("s3_trajectory", self.inputs(scores=scores)).words()
        self.assertEqual(words.count("Not measured yet"), 2)
        self.assertNotIn("S3 Round", words)

    def test_solana_and_lean(self) -> None:
        canvas = draw("solana_and_lean", self.inputs())
        words = [shape["text"] for shape in texts(canvas)]
        modules = [word for word in words if word in make_charts.MODULES]
        self.assertEqual(modules, ["curve", "checks", "extensions", "walk"])
        for text in ("11/50", "24/50", "27/50", "Solana bonding curve: 1 of 2 scored holes closed"):
            self.assertIn(text, words)
        self.assertIn("curve 1, checks 4, extensions 2, walk 4, escrow 1", canvas.words())
        self.assertNotIn("mask", canvas.words())

    def test_the_mask_bug_is_shown_only_with_its_scores(self) -> None:
        for config, confounded in self.rerun_configs():
            with self.subTest(confounded=confounded), mock.patch.object(make_charts, "S1B_CONFIG", config):
                words = [shape["text"] for shape in texts(draw("solana_and_lean", self.inputs(extra=["--s1b-json", self.mask_fix()])))]
                for text in ("0/40", "29/40", "v1, buggy mask", "rerun, fixed mask"):
                    self.assertIn(text, words)
                self.assertIn("tool tasks, same v1 data" + "; the rerun adds DeltaNet layers" * confounded, words)

    def mask_panel(self, *scores: object) -> tuple[list[dict], list[tuple[str, float]]]:
        """The texts of the panel, and the colour and share of each bar in it. Nothing is drawn for a share of 0."""
        canvas = draw("solana_and_lean", self.inputs(extra=["--s1b-json", self.mask_fix(*scores)]))
        top = next(shape["y"] for shape in texts(canvas) if shape["text"] == "The v1 chat mask bug")
        bars = [shape for kind, shape in canvas.shapes if kind == "rect" and shape["x"] > 900 and shape["y"] > top]
        colors = {value: name for name, value in make_charts.LIGHT.items() if name in ("v1", "v2", "baseline", "grid")}
        full = next(bar["w"] for bar in bars if colors[bar["color"]] == "grid")
        shares = [(colors[bar["color"]], round(bar["w"] / full, 3)) for bar in bars if colors[bar["color"]] != "grid"]
        return [shape for shape in texts(canvas) if shape["x"] > 900 and shape["y"] >= top], shares

    def test_the_valid_calls_are_drawn_if_the_strict_score_did_not_move(self) -> None:
        for config, confounded in self.rerun_configs():
            with self.subTest(confounded=confounded), mock.patch.object(make_charts, "S1B_CONFIG", config):
                shapes, bars = self.mask_panel(0, 0, (7, 38))
                words = [shape["text"] for shape in shapes]
                note = "tasks with valid tool calls (strict plan pass: 0/40 → 0/40)" + "; the rerun adds DeltaNet layers" * confounded
                self.assertIn(note, " ".join(words))
                self.assertEqual(note in words, not confounded)  # the longer one needs two lines
                self.assertEqual(words[-4:], ["v1, buggy mask", "7/40", "rerun, fixed mask", "38/40"])
                self.assertEqual(bars, [("v1", 0.175), ("v2", 0.95)])
                measure = make_charts.Canvas(1600, 900, make_charts.LIGHT, make_charts.Fonts()).measure
                for shape in shapes:
                    if shape["anchor"] == "start":
                        self.assertLessEqual(shape["x"] + measure(shape["text"], shape["size"], shape["bold"]), 1600 - make_charts.MARGIN)
        self.assertEqual(self.mask_panel(0, 0, (9, 9))[1], [("v1", 0.225), ("baseline", 0.225)])  # no gain, no accent

    def test_the_strict_score_is_drawn_if_it_moved(self) -> None:
        for scores in ((0, 29), (0, 0), (5, 3)):
            plain = self.mask_panel(*scores)
            self.assertEqual(plain[1], [(name, count / 40) for name, count in zip(("v1", "baseline"), scores) if count])
            self.assertEqual([shape["text"] for shape in plain[0]][-3::2], [f"{count}/40" for count in scores])
            if scores != (0, 0):
                self.assertEqual(self.mask_panel(*scores, (7, 38)), plain)

    def test_counts_of_valid_calls_are_checked(self) -> None:
        self.assertEqual(make_charts.read_mask_fix(self.mask_fix()), make_charts.MaskFix(Rate(0, 40), Rate(29, 40)))
        self.assertEqual(
            make_charts.read_mask_fix(self.mask_fix(0, 0, (7, 38))), make_charts.MaskFix(Rate(0, 40), Rate(0, 40), Rate(7, 40), Rate(38, 40), 9, 77))
        for calls in ((6, 77), (9, 37), (True, 77), ("9", 77), (9.0, 77), (None, 77)):  # each task has at least one
            with self.subTest(calls=calls), self.assertRaisesRegex(Refused, "valid calls do not fit"):
                make_charts.read_mask_fix(self.mask_fix(0, 0, (7, 38), calls))
        with self.assertRaisesRegex(Refused, "valid calls do not fit"):
            make_charts.read_mask_fix(self.mask_fix(0, 0, (0, 38)))
        whole = json.loads(self.mask_fix(0, 0, (7, 38)).read_text(encoding="utf-8"))
        for key in ("tasks_with_valid_call", "valid_calls"):
            with self.assertRaisesRegex(Refused, "belong together"):
                make_charts.read_mask_fix(self.save("half.json", {name: value for name, value in whole.items() if name != key}))
        whole["tasks_with_valid_call"]["fixed_mask"]["total"] = 39
        with self.assertRaisesRegex(Refused, "counted over all 40 tasks"):
            make_charts.read_mask_fix(self.save("other.json", whole))


class ExtraBaselineTests(Workspace):
    """`--extra-baseline` in the figures."""

    def extra(self, count: int = 1, **options) -> make_charts.Inputs:
        scores, flags = with_extra(options.get("strict", 38)), list(EXTRA_FLAG)
        for number in range(1, count):
            scores["runs"].append(scored_run(f"more_{number}", {name: value + 5 for name, value in EXTRA_SCORES.items()}, model=f"other/{number}"))
            flags += ["--extra-baseline", f"A rather long name {number}=more_{number}"]
        return self.inputs(scores=scores, extra=flags, **options)

    def test_the_hero_shows_it_on_the_strict_track_only(self) -> None:
        for style, colors in make_charts.STYLES.items():
            canvas = draw("hero_proofbench", self.extra(), style)
            divider = next(s["points"][0][0] for kind, s in canvas.shapes if kind == "line" and s["points"][0][0] == s["points"][1][0])
            body = [shape for shape in texts(canvas) if shape["y"] > 200]
            left, right = ([shape["text"] for shape in body if (shape["x"] < divider) == side] for side in (True, False))
            self.assertEqual([text for text in left if text.isdigit()], ["7", "4", "35", "22", "38"])
            self.assertIn(EXTRA, left)
            self.assertIn("same harness, no-think", left)
            self.assertNotIn(EXTRA, " ".join(right))
            self.assertEqual([text for text in right if text.isdigit()], ["61"])
            bars = [shape for kind, shape in canvas.shapes if kind == "rect"]
            full = next(shape["w"] for shape in bars if shape["bar"])
            for color, share in (("v2", 0.38), ("extra1", 0.22)):
                found = [shape["w"] / full for shape in bars if shape["color"] == colors[color]]
                self.assertEqual(len(found), 1, color)
                self.assertAlmostEqual(found[0], share)

    def test_it_never_changes_a_title(self) -> None:
        for strict in (38, 31):  # the extra baseline closes 22
            for name in make_charts.FIGURES:
                titles = [
                    max(texts(draw(name, inputs)), key=lambda shape: shape["size"] if shape["y"] < 160 else 0)["text"]
                    for inputs in (self.inputs(strict=strict), self.extra(strict=strict))
                ]
                self.assertEqual(titles[0], titles[1])
                self.assertNotIn(EXTRA, titles[1])

    def test_no_row_of_the_hero_touches_the_next_one(self) -> None:
        for count in (1, 2, 3):
            canvas = draw("hero_proofbench", self.extra(count))
            grid = [shape for kind, shape in canvas.shapes if kind == "rect" and shape["bar"] and shape["color"] == make_charts.LIGHT["grid"]]
            names = [next(t for t in texts(canvas) if t["x"] == make_charts.MARGIN and 0 < bar["y"] - t["y"] < 30) for bar in grid]
            self.assertEqual(len(grid), 4 + count)
            for bar, name, after, below in zip(grid, names, grid[1:], names[1:]):
                self.assertLess(bar["y"] + bar["h"], below["y"] - 0.75 * below["size"])
                self.assertLess(name["y"], bar["y"])
                self.assertLess(below["y"], after["y"])
            self.assertLess(grid[-1]["y"] + grid[-1]["h"], 830)

    def test_domains_modules_and_lean_show_it(self) -> None:
        for count in (1, 3):
            inputs = self.extra(count)
            domains = draw("s3_trajectory", inputs)
            self.assertIn("accepted after 1+1 · base 7% → v1 10% → v2 44%", domains.words())
            self.assertIn(f"{EXTRA} 21%", domains.words())
            rings = [shape for kind, shape in domains.shapes if kind == "dot" and shape["color"] == make_charts.LIGHT["extra1"]]
            self.assertEqual(len(rings), 1 + 15)  # the legend, and one for each domain
            solana = draw("solana_and_lean", inputs)
            words = [shape["text"] for shape in texts(solana)]
            self.assertEqual(words.count(EXTRA), 2)  # the legend of the modules, and a row of the Lean tasks
            self.assertIn("31/50", words)
            closed = inputs.book.get(EXTRA, "rat_sdk").groups["walk"][1]
            self.assertIn(str(closed), words)
            for canvas in (domains, solana):
                for shape in texts(canvas):
                    if shape["anchor"] == "start":
                        self.assertLessEqual(shape["x"] + canvas.measure(shape["text"], shape["size"], shape["bold"]), 1600)

    def test_the_command_line_draws_it(self) -> None:
        with mock.patch.object(make_charts, "Image", None):
            code, output = self.run_main(make_charts, [*self.arguments(scores=with_extra()), *EXTRA_FLAG])
        self.assertEqual(code, 0, output)
        self.assertNotIn("qwen4_35ba3b", output)  # it is no folder without a role
        for name in make_charts.FIGURES:
            self.assertIn(f">{EXTRA}", (self.out / f"{name}.svg").read_text(encoding="utf-8"))

    def test_a_benchmark_that_it_was_not_run_on_is_named(self) -> None:
        inputs = self.inputs(scores=with_extra(passed={"rattlebench_1000": 213}), extra=EXTRA_FLAG)
        self.assertEqual([note for note in make_charts.notes_on(inputs) if EXTRA in note], [
            f"no {name} run of {EXTRA}, so it is not shown there" for name in ("proofbench_strict", "rat_sdk", "lean_50")])
        self.assertNotIn(EXTRA, draw("hero_proofbench", inputs).words())
        self.assertIn(EXTRA, draw("s3_trajectory", inputs).words())

    def test_only_a_verified_run_of_another_model_is_taken(self) -> None:
        def flag(value: str) -> list[str]:
            return ["--extra-baseline", value]

        repaired = {"repair_turns": 0}
        for pattern, scores, flags in (
            ("scores.json has no such folder", scores_json(), EXTRA_FLAG),
            ("already shown as v1", scores_json(), flag(f"{EXTRA}=v1")),
            (f"already shown as {EXTRA}", with_extra(), [*EXTRA_FLAG, *flag("Again=qwen4_35ba3b")]),
            ("no other model", with_extra(model="Qwen/Qwen3.5-4B"), EXTRA_FLAG),  # the default of eval_vllm.py --model
            ("was run as attempt 1, and not as 1.1", with_extra(passed={"rattlebench_1000": 213}, **repaired), EXTRA_FLAG),
            ("room for 3", scores_json(), [part for number in range(4) for part in flag(f"M{number}=m{number}")]),
            ("the label is taken", with_extra(), flag("GPT-5.6 luna=qwen4_35ba3b")),
            ("the label is taken", with_extra(), flag("V2=qwen4_35ba3b")),
            ("the label is taken", with_extra(), [*EXTRA_FLAG, *EXTRA_FLAG]),
            ("write Label=FOLDER", with_extra(), flag("qwen4_35ba3b")),
            ("write Label=FOLDER", with_extra(), flag("=qwen4_35ba3b")),
            ("write Label=FOLDER", with_extra(), flag("a | b=qwen4_35ba3b")),
        ):
            with self.subTest(pattern=pattern, flags=flags), self.assertRaisesRegex(Refused, pattern):
                self.inputs(scores=scores, extra=flags)
        scores = with_extra()
        scores["problems"] = ["qwen4_35ba3b/rat_sdk: 3 tasks are missing and 0 are unknown"]
        with self.assertRaisesRegex(Refused, "3 tasks are missing"):
            self.inputs(scores=scores, extra=EXTRA_FLAG)

    def test_its_name_is_public_and_a_banned_one_is_refused(self) -> None:
        self.assertEqual(make_charts.public_problems("card", EXTRA), [])
        self.assertEqual(list(hygiene_check.scan_text("card", EXTRA)), [])
        for rule in ("legacy project name", "other fine-tune name", "name of a tool"):
            for module in (make_charts, build_release_card):
                with self.subTest(rule=rule, module=module.__name__):
                    flags = ["--extra-baseline", f"{WORDS[rule]} 7B=qwen4_35ba3b"]
                    code, output = self.run_main(module, [*self.arguments(scores=with_extra()), *flags])
                    self.assertEqual(code, 2)
                    self.assertIn(rule, output)
                    self.assertFalse(self.out.exists())


class InputTests(Workspace):
    def refused(self, pattern: str, **options) -> None:
        with self.assertRaisesRegex(Refused, pattern):
            self.inputs(**options)

    def test_scores_that_do_not_add_up_are_refused(self) -> None:
        def changed(change) -> dict:
            scores = scores_json()
            change(scores, scores["runs"][7]["benchmarks"]["proofbench_strict"])
            return scores

        def percent(scores: dict, strict: dict) -> None:
            strict["scores"]["final"]["pct"] = 58.0

        def total(scores: dict, strict: dict) -> None:
            strict["scores"]["final"] = {"passed": 58, "total": 100, "pct": 58.0}

        def problem(scores: dict, strict: dict) -> None:
            scores["problems"] = ["v2: a proof is no longer accepted"]

        def protocol(scores: dict, strict: dict) -> None:
            strict["scores"]["final_means"] = "pass@4"

        def file(scores: dict, strict: dict) -> None:
            strict["run"]["benchmark_sha256"] = "0" * 64

        for change, pattern in (
            (percent, "58.0% is not 38/100"), (total, "do not add up"), (problem, "no longer accepted"), (protocol, "no complete 1.1 run"),
            (file, "different benchmark files"),
        ):
            self.refused(pattern, scores=changed(change))

    def test_the_search_must_be_a_complete_run_on_the_cpu(self) -> None:
        for name, value, pattern in (
            ("vllm", search_json(backend="vllm"), "no search on a CPU"), ("part", search_json(20, tasks=50), "not complete"),
            ("strict", search_json() | {"track": "proofbench_strict"}, "no summary of track 2"),
        ):
            self.refused(pattern, search=None, extra=["--track2-json", self.save(f"{name}.json", value)])

    def test_two_runs_for_one_role_need_a_choice(self) -> None:
        scores = scores_json()
        scores["runs"].append(copy.deepcopy(scores["runs"][7]) | {"folder": "v2_final"})
        self.refused("--run v2=FOLDER", scores=scores)
        self.assertEqual(self.inputs(scores=scores, extra=["--run", "v2=v2_final"]).book.strict("v2").folder, "v2_final")
        self.refused("roles are", extra=["--run", "v2=missing"])

    def test_memory_belongs_to_the_frozen_file(self) -> None:
        self.assertEqual(self.inputs().weights[:4], (manifest_json()["files"][0]["name"], GGUF_BYTES, GGUF_SHA, 3.412))
        report = report_json()
        report["variants"][0]["sha256"] = "0" * 64
        self.refused("no file with the frozen hash", extra=["--gguf-report", self.save("other.json", report)])

    def test_the_baseline_is_counted_from_the_table_of_the_study(self) -> None:
        published = self.inputs().published
        self.assertEqual(published[:3], (Rate(26, 100), Rate(35, 100), ("List-273", "List-278", "List-285", "List-288")))
        self.assertEqual(published.others, (Rate(100, 100),))

    def test_scenarios(self) -> None:
        for strict, search, expected in ((36, None, "A"), (100, 0, "A"), (35, 50, "B"), (35, 49, "C"), (0, None, "C")):
            self.assertEqual(make_charts.scenario(Rate(strict, 100), None if search is None else Rate(search, 100)), expected)

    def test_roles_by_folder_name(self) -> None:
        for folder, role in {
            "base_qwen35_4b": "base", "v2_s2_think": "s2", "s3-round-2": "s3_r2", "v2_s3_dpo": "s3_dpo", "v2_nothink": "v2",
            "v2_q4_k_m_imatrix": "q4", "v2_fp16": "fp16", "v2_bf16": "bf16", "deltanet_hybrid": "hybrid", "v2_q4_hybrid": "hybrid",
            "v2_q5": "q5", "SVMini-4B-v2": "v2", "v20": None, "notes": None,
        }.items():
            self.assertEqual(make_charts.role_of(folder), role, folder)

    def test_every_variant_of_the_quantization_script_has_a_role(self) -> None:
        from vast_gguf import MODEL_NAME, VARIANTS

        roles = {"Q4_K_M-imatrix": "q4", "Q4_K_M-deltanet-q6k-imatrix": "hybrid", "Q5_K_M-imatrix": "q5"}
        self.assertEqual(set(roles), set(VARIANTS))
        for variant, role in roles.items():
            for folder in (variant, f"v2_{variant}", f"{MODEL_NAME}-{variant}", f"{MODEL_NAME}-{variant}_nothink"):
                self.assertEqual(make_charts.role_of(folder), role, folder)
            self.assertIn(role, make_charts.FORMATS)
            self.assertNotIn(role, make_charts.UNQUANTIZED)


# ---- the video

COMMAND = "svmini prove proofs/curve/proofs/Lib.antt"
TITLE = "svmini prove · llama-server -m SVMini-4B-v2-Q4_K_M-imatrix.gguf · CPU only"


def png_size(path: Path) -> tuple[int, int]:
    return struct.unpack(">II", path.read_bytes()[16:24])


class TimelineTests(unittest.TestCase):
    def test_the_fixture_has_the_form_of_a_real_trace(self) -> None:
        trace, source = trace_json(), (REPO_ROOT / "svmini" / "prover.py").read_text(encoding="utf-8")
        self.assertEqual(render_demo_video.TRACE_SCHEMA, TRACE_SCHEMA)
        self.assertEqual(set(trace), set(FileResult.__dataclass_fields__) - {"text"} | {"schema", "config"})
        self.assertEqual(set(trace["holes"][0]), set(HoleResult.__dataclass_fields__))
        used = {event["event"] for hole in trace["holes"] for event in hole["trace"]}
        self.assertLessEqual(used, set(re.findall(r'_emit\("(\w+)"', source)))

    def test_clock_and_checks_never_run_backwards(self) -> None:
        timeline = render_demo_video.Timeline(trace_json(), COMMAND, 15.0)
        frames = list(timeline.frames(30))
        self.assertEqual([number for number, _, _ in frames], list(range(450)))
        self.assertEqual([second for _, second, _ in frames], [number / 30 for number in range(450)])
        states = [state for _, _, state in frames]
        for before, now in zip(states, states[1:]):
            self.assertLessEqual((before.typed, before.checks, before.verified), (now.typed, now.checks, now.verified))
            self.assertLessEqual(before.clock, now.clock)
        self.assertEqual((states[0].typed, states[0].checks, states[0].clock, states[0].lines), (0, 0, 0.0, ()))
        self.assertTrue(all(state.typed == len(COMMAND) for state in states if state.lines))
        self.assertEqual((states[-1].checks, states[-1].clock, states[-1].verified), (8, 41.9, True))
        self.assertGreater(sum(state.verified for state in states), 60)  # two seconds to read the verdict

    def test_the_tree_grows_in_the_order_of_the_search(self) -> None:
        frames = render_demo_video.Timeline(trace_json(), COMMAND, 15.0).frames(30)
        shown = ["\n".join("".join(text for text, _ in line) for line in state.lines) for _, _, state in frames]
        steps = [
            "[hole 2/2] is_quotient:14  ?", "goal ⊢ x / d ≡ q", "├─ decompose ?h1, ?h2 (typechecked)", "│  ├─ ?h1 ⊢ q * d ≤ x",
            "│  ├─ ?h1 ✓ ⊢ q * d ≤ x", "│  └─ ?h2 ⊢ x < (q + 1) * d", "│  └─ ?h2 ✓ ⊢ x < (q + 1) * d", "└─ ✓ closed · 5 checks · 30.4 s",
        ]
        first = [next(number for number, text in enumerate(shown) if step in text) for step in steps]
        self.assertEqual(first, sorted(first))

    def test_highlight_keeps_the_text(self) -> None:
        for term in ("div-eq_of_lt-le d ?h1 (omega only (is, under))", "q₁ * 2 ^ 26 ≡ λ x. x", ""):
            self.assertEqual("".join(text for text, _ in render_demo_video.highlight(term)), term)
        self.assertIn(("?h1", render_demo_video.HOLE), render_demo_video.highlight("f ?h1"))


@needs_pillow
class VideoTests(Workspace):
    def render(self, *options: object, trace: dict | None = None) -> tuple[int, str]:
        path = self.save("trace.json", trace or trace_json())
        return self.run_main(render_demo_video, ["--trace", path, "--file", "proofs/curve/proofs/Lib.antt", "--out-dir", self.out, *options])

    def test_dry_run_frames(self) -> None:
        with mock.patch.object(render_demo_video, "find_ffmpeg", side_effect=AssertionError("a dry run needs no ffmpeg")):
            code, output = self.render("--dry-run-frames", 9)
        self.assertEqual(code, 0, output)
        rows = json.loads((self.out / "frames" / "frames.json").read_text(encoding="utf-8"))
        self.assertEqual(len(rows), 9)
        self.assertEqual((rows[0]["t"], rows[0]["typed"], rows[-1]["t"], rows[-1]["typed"]), (0.0, "", 14.967, COMMAND))
        self.assertEqual([row["t"] for row in rows], sorted(row["t"] for row in rows))
        last = rows[-1]
        self.assertEqual((last["verified"], last["antt_checks"], last["elapsed_s"]), (True, 8, 41.9))
        self.assertFalse(rows[4]["verified"])
        for row in rows:
            self.assertEqual(png_size(self.out / "frames" / row["file"]), (1280, 720))
        self.assertEqual(png_size(self.out / "demo_thumbnail.png"), (1280, 720))
        self.assertFalse((self.out / "demo_prove_cpu.mp4").exists())

    def test_the_command_names_the_file_and_the_title_the_model_server(self) -> None:
        hybrid = "SVMini-4B-v2-Q4_K_M-deltanet-q6k-imatrix.gguf"
        for options, title in (((), TITLE), (("--model", hybrid), f"svmini prove · llama-server -m {hybrid} · CPU only")):
            with mock.patch.object(render_demo_video, "Screen", wraps=render_demo_video.Screen) as screen:
                code, output = self.render("--dry-run-frames", 1, *options)
            self.assertEqual(code, 0, output)
            self.assertEqual(screen.call_args.args[1:3], (title, COMMAND))
            width = sum(font.getlength(run) for font, run in make_charts.Fonts().pieces(title, "mono", False, 17))
            self.assertLess(width, 1280 - 2 * 110)  # beside the three dots

    def test_frames_only_writes_every_frame(self) -> None:
        code, output = self.render("--frames-only", "--duration", 1, "--fps", 8)
        self.assertEqual(code, 0, output)
        self.assertEqual(len(list((self.out / "frames").glob("*.png"))), 8)

    def test_the_last_frame_says_that_the_file_is_verified(self) -> None:
        trace, said = trace_json(), []  # 3494 MiB are 3.7 GB
        timeline = render_demo_video.Timeline(trace, COMMAND, 15.0)
        screen = render_demo_video.Screen(trace, TITLE, COMMAND, 15.0, make_charts.Fonts())
        write = screen._text
        screen._text = lambda draw, x, y, text, *style, **options: said.append(text) or write(draw, x, y, text, *style, **options)
        for second, verdict in ((9.0, False), (14.9, True)):
            said.clear()
            self.assertEqual(screen.draw(timeline.at(second), second).size, (1280, 720))
            self.assertEqual("✓ 0 holes · antt check --no-cache exit 0 · 0 axioms" in said, verdict)
            self.assertLessEqual({"CPU RAM (peak)", "3.7 GB", "antt checks", "elapsed", "time lapse of a recorded run"}, set(said))
        self.assertIn("41.9 s", said)

    def test_a_run_that_proves_nothing_is_refused(self) -> None:
        def without(**fields: object) -> dict:
            return trace_json() | fields

        for trace, pattern in (
            (without(verified=False, status="with_holes"), "did not end in a verified file"), (without(schema="other"), "no trace"),
            (without(peak_rss_includes_server=False), "--server-pid"), (without(holes=[]), "records no search"),
            (without(antt_checks_used=3), "more checks"), (without(file="Other.antt"), "the trace is of Other.antt"),
        ):
            code, output = self.render("--dry-run-frames", 1, trace=trace)
            self.assertEqual(code, 2)
            self.assertIn(pattern, output)
        self.assertFalse(self.out.exists())

    def test_the_words_on_the_screen_are_checked(self) -> None:
        code, output = self.render("--dry-run-frames", 1, "--model", f"{WORDS['legacy project name']}.gguf")
        self.assertEqual(code, 2)
        self.assertIn("must not be published", output)
        self.assertFalse(self.out.exists())

    def test_video_and_gif(self) -> None:
        try:
            ffmpeg = render_demo_video.find_ffmpeg()
        except FileNotFoundError:
            self.skipTest("ffmpeg is not installed")
        code, output = self.render("--duration", 1.5, "--fps", 10)
        self.assertEqual(code, 0, output)
        self.assertEqual((self.out / "demo_prove_cpu.mp4").read_bytes()[4:8], b"ftyp")
        gif = (self.out / "demo_prove_cpu.gif").read_bytes()
        self.assertEqual((gif[:6], struct.unpack("<HH", gif[6:10])), (b"GIF89a", (960, 540)))
        facts = subprocess.run([ffmpeg, "-hide_banner", "-i", str(self.out / "demo_prove_cpu.mp4")], capture_output=True, text=True).stderr
        for text in ("Duration: 00:00:01.50", "h264", "yuv420p", "1280x720", "10 fps"):
            self.assertIn(text, facts)

    def test_without_ffmpeg_the_script_says_what_to_do(self) -> None:
        with mock.patch.object(render_demo_video.shutil, "which", return_value=None), mock.patch.dict(sys.modules, {"imageio_ffmpeg": None}):
            code, output = self.render()
        self.assertEqual(code, 2)
        self.assertIn("--frames-only", output)
        self.assertFalse(self.out.exists())


# ---- model card and thread


class CardTests(Workspace):
    def build(self, *options: object, **inputs) -> tuple[str, str]:
        code, output = self.run_main(build_release_card, [*self.arguments(**inputs), *options])
        self.assertEqual(code, 0, output)
        card, thread = ((self.out / name).read_text(encoding="utf-8") for name in ("MODEL_CARD.md", "X_THREAD_DRAFT.md"))
        return card, thread

    def refused(self, pattern: str, *options: object, **inputs) -> None:
        code, output = self.run_main(build_release_card, [*self.arguments(**inputs), *options])
        self.assertEqual(code, 2, output)
        self.assertRegex(output, pattern)
        self.assertFalse(self.out.exists())

    def posts(self, thread: str, replies: int = 0) -> list[str]:
        """The four posts, and the replies behind them."""
        found = re.findall(r"^## (?:Post \d:|Reply,) [^\n]+\n\n```text\n(.+?)\n```$", thread, re.M | re.S)
        self.assertEqual(len(found), 4 + replies)
        self.assertEqual(thread.count("```"), 8 + 2 * replies)
        for post in found:  # plain text that can be pasted as it is
            self.assertNotRegex(post, r"(?m)^\s*(?:>|[-*] |#)|\*\*")
        return found

    def test_scenario_a_names_the_baseline(self) -> None:
        card, thread = self.build(strict=38)
        self.assertIn("scenario A", thread)
        first = self.posts(thread)[0]
        for text in ("38/100", "GPT-5.6 Luna gets 35", "v1 did: 7/100", "one 2.9 GB file, runs on CPU", "no teacher model"):
            self.assertIn(text, first)
        search = next(part for part in first.split("\n\n") if "61/100" in part)
        self.assertIn("separate protocol", search)
        self.assertNotRegex(search, "Luna|38")
        self.assertIn("GPT-5.6 Luna closes 35", card.split("## Results")[0])

    def test_scenarios_b_and_c_do_not_compare_in_the_headline(self) -> None:
        for strict, search, name in ((31, 61, "B"), (35, 50, "B"), (21, 30, "C"), (35, 49, "C"), (21, None, "C")):
            with self.subTest(strict=strict, search=search):
                card, thread = self.build(strict=strict, search=search)
                self.assertIn(f"scenario {name}", thread)
                first = self.posts(thread)[0]
                self.assertIn(f"7 → {strict} out of 100", first)
                for text in (first, card.split("## Results")[0]):
                    self.assertNotRegex(text, "(?i)gpt|luna|baseline")
                self.assertEqual("bonding curve" in first, name == "C")
                self.assertEqual("bug" in first, name == "C")
                self.assertEqual("separate protocol" in first, search is not None)

    def test_an_extra_baseline_stands_in_the_tables_and_in_a_reply(self) -> None:
        card, thread = self.build(*EXTRA_FLAG, scores=with_extra())
        first = Rate(sum(number % 3 != 2 for number in range(22)), 100)
        for row in (
            f"| {EXTRA} | {first} | 22/100 | `qwen4_35ba3b`, vLLM |", "| RattleBench-1000, after 1+1 | 71/1000 | 96/1000 | 213/1000 | 437/1000 |",
            "| Lean 50, 4 samples each | 11/50 | 24/50 | 31/50 | 27/50 |", f"| Domain | Qwen3.5-4B Base | SVMini-4B v1 | {EXTRA} | SVMini-4B v2 |",
            f"| Module | Qwen3.5-4B Base | SVMini-4B v1 | {EXTRA} | SVMini-4B v2 | Not scored |", "**Prompts of the extra baselines.**",
        ):
            self.assertIn(row, card)
        for benchmark in EXTRA_SCORES:
            self.assertIn(f"| {EXTRA} | `{benchmark}` | `Qwen/{EXTRA}` at `{EXTRA_REVISION}` | vLLM | `v2_strict` | off | n=", card)
        reply = self.posts(thread, replies=1)[4]
        for lines in (
            f"ProofBench, exact 1+1 protocol\n{EXTRA}: 22/100\nSVMini-4B v2: 38/100", f"{EXTRA}: 213/1000\nSVMini-4B v2: 437/1000",
            f"{EXTRA}: 4/15\nSVMini-4B v2: 9/15", "the prompts were made for my model",
        ):
            self.assertIn(lines, reply)
        self.assertNotIn("61", reply)  # the CPU search is another protocol
        search = card.split("### ProofBench, track 2")[1].split("\n### ")[0]
        self.assertNotIn(EXTRA, search)

    def test_an_extra_baseline_never_changes_the_headline(self) -> None:
        for strict, search in ((38, 61), (31, 61), (21, 30)):
            for passed in (4, 22, 60):  # also if it closes more than v2
                with self.subTest(strict=strict, passed=passed):
                    card, thread = self.build(strict=strict, search=search)
                    scores = with_extra(strict, EXTRA_SCORES | {"proofbench_strict": passed})
                    other_card, other_thread = self.build(*EXTRA_FLAG, strict=strict, search=search, scores=scores)
                    self.assertEqual(card.split("## Results")[0], other_card.split("## Results")[0])
                    self.assertEqual(self.posts(thread), self.posts(other_thread, replies=1)[:4])
                    warning = f"{EXTRA} closes {passed}/100 under the strict protocol, and v2 closes {strict}/100. Post 1 does not say so."
                    self.assertEqual(warning in other_thread.split("## Before posting")[1], passed > strict)

    def test_the_provenance_of_an_extra_baseline_claims_no_more_than_its_run(self) -> None:
        scores = with_extra(backend="openai", revision=None, thinking="think", think_budget=1024)
        card, thread = self.build(*EXTRA_FLAG, scores=scores)
        self.assertIn("22/100 | `qwen4_35ba3b`, model server, `<think>` |", card)
        self.assertIn(f"`Qwen/{EXTRA}` at no named revision | model server | `v2_strict` | up to 1024 tokens |", card)
        self.assertIn(f"The runs of {EXTRA} do not all name a revision", thread.split("## Before posting")[1])
        card, thread = self.build(*EXTRA_FLAG, scores=with_extra())
        self.assertNotIn("do not all name a revision", thread)
        card, thread = self.build()
        self.assertNotIn("extra baseline", card)
        self.assertNotIn("## Reply", thread)

    def test_hashes_and_scores_are_verbatim(self) -> None:
        card, thread = self.build()
        self.assertIn(GGUF_SHA, card)
        self.assertIn(str(GGUF_BYTES), card)
        self.assertIn(f"sha256 {GGUF_SHA}", self.posts(thread)[1])
        frozen = (REPO_ROOT / "benchmarks" / "FROZEN_BENCHMARKS.sha256").read_text(encoding="utf-8")
        shown = [value for value in re.findall(r"\b[0-9a-f]{64}\b", card) if value != GGUF_SHA]
        self.assertEqual(len(shown), 5)
        for value in shown:
            self.assertIn(value, frozen)
        for row in (
            "| Qwen3.5-4B Base | 3/100 | 4/100 |", "| SVMini-4B v1 | 5/100 | 7/100 |", "| GPT-5.6 Luna | 26/100 | 35/100 |",
            "| **SVMini-4B v2** | **26/100** | **38/100** |", "| RattleBench-1000, after 1+1 | 71/1000 | 96/1000 | 437/1000 |",
            "| Lean 50, 4 samples each | 11/50 | 24/50 | 27/50 |", "| curve | 0/2 | 0/2 | 1/2 | 1 |",
        ):
            self.assertIn(row, card)

    def test_every_score_comes_from_the_inputs(self) -> None:
        proofs = self.save("r4.json", {"received_at": "2026-12-27 15:00 UTC", "proofs": {"passed": 5, "total": 12}})
        scores = with_extra()
        card, thread = self.build("--s1b-json", self.mask_fix(), "--r4hu1k-json", proofs, *EXTRA_FLAG, scores=scores)
        known = {(35, 100), (26, 100), (61, 100), (0, 40), (29, 40), (5, 12)}

        def collect(value: object) -> None:
            if isinstance(value, dict):
                if type(value.get("passed")) is int:
                    known.add((value["passed"], value["total"]))
                for item in value.values():
                    collect(item)

        for run in scores["runs"]:
            collect(run["benchmarks"])
        shown = {tuple(map(int, pair)) for text in (card, thread) for pair in re.findall(r"(?<![\w/.])(\d+)/(\d+)(?![\w/.])", text)}
        self.assertGreater(len(shown), 40)
        self.assertLessEqual(shown, known)

    def test_the_search_stands_in_a_section_of_its_own(self) -> None:
        card, _ = self.build()
        sections = {part.split("\n")[0]: part for part in card.split("\n### ")[1:]}
        strict = sections["ProofBench, track 1: exact 1+1 strict protocol"]
        search = sections["ProofBench, track 2: CPU search with at most 64 checks"]
        self.assertNotIn("61/100", strict)
        self.assertNotIn("svmini prove", strict)
        self.assertIn("61/100", search)
        self.assertIn("Do not compare it with track 1", search)
        self.assertNotIn("Luna", search)

    def test_a_task_that_all_models_missed_is_a_punchline(self) -> None:
        for strict, place in ((38, 0), (31, 1)):
            card, thread = self.build(strict=strict, always=("List-278", "rat-sdk/curve/long_division"))
            for number, post in enumerate(self.posts(thread)):
                self.assertEqual("List-278" in post, number == place)
            self.assertRegex(card, r"v2 closed List-278.* on attempt 1")
        _, thread = self.build()
        self.assertNotIn("List-", thread)

    def test_proofs_count_only_after_the_freeze(self) -> None:
        late, early = (
            self.save(f"{name}.json", {"received_at": f"2026-12-27 {clock} UTC", "proofs": [{"id": "a", "passed": True}, {"id": "b", "passed": False}]})
            for name, clock in (("late", "09:31"), ("early", "09:30"))
        )
        self.refused("the weights were frozen at 2026-12-27 09:30 UTC", "--r4hu1k-json", early)
        card, thread = self.build("--r4hu1k-json", late)
        self.assertIn("@r4hu1k sent theirs. v2 closed 1 of 2", self.posts(thread)[1])
        self.assertIn("arrived at 2026-12-27 09:31 UTC. v2 closed 1 of 2", card)

    def test_the_mask_bug_has_a_score_only_if_one_is_given(self) -> None:
        card, thread = self.build()
        self.assertNotIn("/40", card + thread)
        self.assertIn("<think>", self.posts(thread)[2])
        for config, confounded in self.rerun_configs():
            with self.subTest(confounded=confounded), mock.patch.object(make_charts, "S1B_CONFIG", config):
                card, thread = self.build("--s1b-json", self.mask_fix())
                third = self.posts(thread)[2]
                self.assertIn("tool tasks, same data: 0/40 with the old mask, 29/40 with the fixed one", third)
                self.assertIn("| Rerun, fixed mask | 29/40 |", card)
                self.assertEqual("not the mask alone" in third, confounded)
                for caveat in ("The rerun also trains all 12 projections, where v1 trained 7", "not due to the mask alone", "changed two things"):
                    self.assertEqual(caveat in card, confounded, caveat)

    def test_an_unmoved_strict_score_stands_beside_the_valid_calls(self) -> None:
        for config, confounded in self.rerun_configs():
            with self.subTest(confounded=confounded), mock.patch.object(make_charts, "S1B_CONFIG", config):
                card, thread = self.build("--s1b-json", self.mask_fix(0, 0, (7, 38)))
                section = card.split("## What was wrong in v1")[1].split("\n## ")[0]
                self.assertIn(
                    "| Training on the v1 data | Tasks with valid tool calls | Valid calls | Strict plan pass |\n| --- | --- | --- | --- |\n"
                    "| v1, buggy mask | 7/40 | 9 | 0/40 |\n| Rerun, fixed mask | 38/40 | 77 | 0/40 |\n", section)
                self.assertIn("A call is valid if a tool of the task accepted it. A strict pass also needs", section)
                third = self.posts(thread)[2].split("\n\n")
                self.assertIn(
                    "same v1 data with the fixed mask: tasks making valid tool calls went 7/40 → 38/40 (9 → 77 valid calls), while strict "
                    "end-to-end plan pass stayed 0/40 → 0/40", third)
                self.assertNotIn("with the old mask", thread)
                shown = set(re.findall(r"(?<![\w/])\d+/40(?![\w/])", card + thread))
                self.assertEqual(shown, {"0/40", "7/40", "38/40"})
                for text in (card, thread):
                    self.assertEqual(make_charts.public_problems("text", text), [])
                self.assertEqual("not due to the mask alone" in section, confounded)
                self.assertEqual("changed two things" in card.split("## LIMITATIONS")[1], confounded)

    def test_a_strict_score_that_moved_leads_the_post(self) -> None:
        for buggy, fixed in ((0, 29), (5, 3)):
            card, thread = self.build("--s1b-json", self.mask_fix(buggy, fixed, (7, 38)))
            self.assertIn(f"| v1, buggy mask | 7/40 | 9 | {buggy}/40 |\n| Rerun, fixed mask | 38/40 | 77 | {fixed}/40 |", card)
            self.assertIn(f"tool tasks, same data: {buggy}/40 with the old mask, {fixed}/40 with the fixed one", self.posts(thread)[2])
            self.assertNotIn("valid tool calls", thread)
        card, thread = self.build("--s1b-json", self.mask_fix(0, 0))  # nothing was counted
        self.assertIn("| Training on the v1 data | Tool tasks |\n| --- | --- |\n| v1, buggy mask | 0/40 |\n| Rerun, fixed mask | 0/40 |", card)
        self.assertIn("0/40 with the old mask, 0/40 with the fixed one", self.posts(thread)[2])
        self.assertNotIn("alid call", card + thread)

    def test_the_card_names_the_format_that_the_merge_report_names(self) -> None:
        for dtype, name, other in (("float16", "FP16", "FP32"), ("float32", "FP32", "FP16")):
            card, thread = self.build("--freeze-manifest", self.save("saved.json", manifest_json(dtype)))
            self.assertIn(f"the adapter is merged in FP32, and the merged weights are saved as {name}. BF16 is used for neither", card)
            self.assertNotIn(f"saved as {other}", card)
            self.assertNotIn("--merged-dir", thread)
        manifest = manifest_json()
        manifest.pop("merged")  # `freeze_weights.py` ran without --merged-dir
        card, thread = self.build("--freeze-manifest", self.save("saved.json", manifest))
        self.assertNotIn("**Merge:**", card)
        self.assertIn("so the card does not say how they were merged", thread.split("## Before posting")[1])

    def test_weights_that_were_saved_in_bf16_are_refused(self) -> None:
        self.refused("saved as bfloat16", "--freeze-manifest", self.save("saved.json", manifest_json("bfloat16")))

    def test_the_merge_report_of_the_gguf_build_counts_for_the_frozen_adapter(self) -> None:
        def build(adapter: str | None, dtype: str = "float16", **change: str) -> list[object]:
            manifest, report = manifest_json(), report_json()
            report["merged"] = manifest_json(dtype)["merged"]
            report["merged"]["merge_report"] |= change
            manifest.pop("merged")  # `freeze_weights.py` ran without --merged-dir
            if adapter:
                manifest["adapter"] = {"pairs": EXPECTED_LORA_PAIR_COUNT, "sha256": adapter}
            return ["--freeze-manifest", self.save("saved.json", manifest), "--gguf-report", self.save("built.json", report)]

        for dtype, name in (("float16", "FP16"), ("float32", "FP32")):
            card, thread = self.build(*build("a7" * 32, dtype))
            self.assertIn(f"the merged weights are saved as {name}.", card)
            self.assertNotIn("how they were merged", thread)
        for adapter in ("b8" * 32, None):  # another adapter, or none that could be compared
            card, thread = self.build(*build(adapter))
            self.assertNotIn("**Merge:**", card)
            self.assertIn("so the card does not say how they were merged", thread.split("## Before posting")[1])
        (self.out / "MODEL_CARD.md").unlink()
        (self.out / "X_THREAD_DRAFT.md").unlink()
        self.out.rmdir()
        self.refused("saved as bfloat16", *build("a7" * 32, "bfloat16"))
        self.refused("merged in float16", *build("a7" * 32, merge_dtype="float16"))

    def with_v2(self, model: str, backend: str = "openai") -> dict:
        """The scores, with v2 run on the given file."""
        scores = scores_json()
        for run in scores["runs"]:
            if run["folder"] == "v2":
                for entry in run["benchmarks"].values():
                    entry["run"] |= {"backend": backend, "model": model}
        return scores

    def test_strict_scores_of_other_weights_than_the_frozen_file_are_disclosed(self) -> None:
        frozen, title = manifest_json()["files"][0]["name"], "**Weights behind the strict score.**"
        for model, said in (
            ("v2_f16.gguf", "measured on the unquantized FP16 weights (`v2_f16.gguf`), and not on the frozen file"),
            ("merged/model-F16.gguf", "measured on the unquantized FP16 weights (`model-F16.gguf`), and not on the frozen file"),
            ("v2_q8.gguf", "measured on `v2_q8.gguf`, and not on the frozen file"),
        ):
            with self.subTest(model=model):
                card, _ = self.build(scores=self.with_v2(model))
                limits = card.split("## LIMITATIONS")[1]
                self.assertEqual(limits.count(title), 1)
                self.assertIn(said, limits)
                self.assertNotIn("measured with vLLM", limits)
                self.assertNotIn("The frozen file itself was checked", limits)  # nothing in these inputs shows it
        self.assertNotIn(title, self.build(scores=self.with_v2(frozen))[0])

        scores, search = self.with_v2("v2_f16.gguf"), search_json()
        search["run"]["model"] = frozen
        scores["runs"].append(scored_run("v2_q4_k_m_imatrix", {"dev_150": 41}, backend="openai", model=frozen))
        scores["runs"] = [run for run in scores["runs"] if run["folder"] in ("base", "v1", "v2", "v2_q4_k_m_imatrix")]
        card, _ = self.build("--track2-json", self.save("searched.json", search), scores=scores)
        self.assertIn("The frozen file itself was checked on dev_150 (41/90) and in the search of track 2.", card)

    def test_a_search_with_gpu_offload_is_disclosed(self) -> None:
        title = "**Hardware of the search.**"
        self.assertEqual(self.inputs().search.peak_rss_mb, 3300.0)
        self.assertNotIn(title, self.build()[0])  # as much as on a CPU
        self.assertNotIn(title, self.build(search=None)[0])
        search = search_json()
        search["cost"]["peak_rss_mb"] = 8143.5  # MiB
        search["run"]["model"] = manifest_json()["files"][0]["name"]
        card, _ = self.build("--track2-json", self.save("searched.json", search))
        limits = card.split("## LIMITATIONS")[1]
        for text in (
            title, "ran the frozen GGUF file in `llama-server` with GPU offload", "reached 8.5 GB of memory", "`svmini prove` on a single file needs no GPU",
            "`gguf_build_report.json` were measured on the CPU alone (`-ngl 0`)",
        ):
            self.assertIn(text, limits)
        del search["cost"]  # summaries of older runs
        path = self.save("searched.json", search)
        self.assertIsNone(make_charts.read_search(path).peak_rss_mb)
        self.assertNotIn(title, self.build("--track2-json", path)[0])

    def test_the_card_is_complete(self) -> None:
        card, thread = self.build("--repo-url", "https://example.org/svmini", "--hf-repo", "someone/SVMini-4B-v2", "--dataset-url", "https://example.org/data")
        self.assertTrue(card.startswith("---\nlicense: apache-2.0\nbase_model: Qwen/Qwen3.5-4B\n"))
        for text in (
            "## Model", "12 projections", "`in_proj_qkv`", "24 use Gated DeltaNet", "saved as FP16", "9 GiB of memory", "`imatrix`", "## Frozen files",
            "## Reproduce the scores", "## LIMITATIONS", "in one batch", "one task at a time", "The other models of that study close 100",
            "measured with vLLM, and not with the GGUF file",
        ):
            self.assertIn(text, card)
        self.assertNotIn("<repo-url>", card + thread)
        self.assertIn("pip install git+https://example.org/svmini", self.posts(thread)[3])
        self.assertIn("weights: https://huggingface.co/someone/SVMini-4B-v2", self.posts(thread)[3])

    def test_the_commands_exist(self) -> None:
        from vast_gguf import SERVER_CTX

        card, _ = self.build()
        self.assertEqual(build_release_card.SERVER_CONTEXT, SERVER_CTX)
        for command in re.findall(r"python3 (scripts/\w+\.py)((?:[^\n]|\\\n)*)", card):
            source = (REPO_ROOT / command[0]).read_text(encoding="utf-8")
            source += (REPO_ROOT / "svmini" / "prover.py").read_text(encoding="utf-8") if "track2" in command[0] else ""
            for flag in re.findall(r"--[\w-]+", command[1]):
                self.assertIn(f'"{flag}"', source, command[0])

    def test_open_points_are_listed_outside_the_posts(self) -> None:
        _, thread = self.build()
        notes = thread.split("## Before posting")[1]
        for text in ("Fill in `<repo-url>`", "was measured with vLLM", "no results on the proofs"):
            self.assertIn(text, notes)

    def test_inputs_that_carry_no_headline_are_refused(self) -> None:
        self.clear_proofbench_dir()
        self.refused("--freeze-manifest", weights=False)
        self.refused("--proofbench-dir", published=False)
        self.refused("No planned headline fits", strict=7)
        only = scores_json()
        only["runs"] = [run for run in only["runs"] if run["folder"] == "v2"]
        self.refused("one of v1 or the base model", scores=only)
        other = scores_json()
        for run in other["runs"]:
            if "lean_50" in run["benchmarks"]:
                run["benchmarks"]["lean_50"]["run"]["benchmark_sha256"] = "0" * 64
        self.refused("another file than the frozen one", scores=other)

    def test_a_banned_word_stops_both_files(self) -> None:
        for rule, word in WORDS.items():
            with self.subTest(rule=rule):
                self.refused(rule, "--dataset-url", f"https://example.org/ {word} x")


@needs_sources
class DatasetTests(Workspace):
    """The packed training data. The records are small, the frozen benchmarks that they are compared with are the real ones."""

    def record(self, number: int, bucket: str = "pure_antt", **fields: object) -> dict:
        return {
            "id": f"s1/{bucket}/{number}", "bucket": bucket, "antt_verified": bucket == "pure_antt", "verification_source": "antt_hole",
            "messages": [{"role": "user", "content": f"Close hole {number}."}, {"role": "assistant", "content": f"refl {{x = {number}}}"}],
        } | fields

    def lines(self, name: str, records: list[dict]) -> Path:
        path = self.folder / name
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
        return path

    def pack(self, *options: object) -> tuple[int, str]:
        return self.run_main(package_release_dataset, ["--out-dir", self.out, *options])

    def test_a_clean_corpus_is_packed_with_exact_counts(self) -> None:
        records = [self.record(number) for number in range(3)]
        records.append(self.record(3, "rattle_proof", verification_source="pinned_rattle_3237c1496", path="antt/third_party/cubical/src/Some.antt"))
        first = self.lines("s1.jsonl", records)
        second = self.lines("round.jsonl", [records[0], self.record(9, "s3_ei", verified=True)])
        manifest = {
            "train_sha256": hashlib.sha256(first.read_bytes()).hexdigest(), "records": 4, "tokens": {"total": 1234},
            "buckets": {"pure_antt": {"count": 3}, "rattle_proof": {"count": 1}},
        }
        code, output = self.pack("--s1-file", first, "--s3-file", second, "--s1-manifest", self.save("s1_manifest.json", manifest))
        self.assertEqual(code, 0, output)
        self.assertEqual(
            sorted(path.name for path in self.out.iterdir()),
            ["DATASET_CARD.md", "NOTICE", "SHA256SUMS.txt", "train_s1.jsonl", "train_s3_r1.jsonl"],
        )
        for name, source in (("train_s1.jsonl", first), ("train_s3_r1.jsonl", second), ("NOTICE", REPO_ROOT / "benchmarks" / "NOTICE")):
            self.assertEqual((self.out / name).read_bytes(), source.read_bytes())
        sums = dict(reversed(line.split("  ")) for line in (self.out / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines())
        self.assertEqual(sums, {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in self.out.iterdir() if path.name != "SHA256SUMS.txt"
        })
        card = (self.out / "DATASET_CARD.md").read_text(encoding="utf-8")
        for text in (
            "license: apache-2.0", "The 6 conversations", "the number of teacher models is 0", "| `pure_antt` | 3 | 75.0% |", "| `rattle_proof` | 1 | 25.0% |",
            "| `s3_ei` | 1 | 50.0% |", "it has 1,234 tokens", "accepted the answer of 3 records", "1 more are proofs of Rattle programs",
            "1 of them are repeated from `train_s1.jsonl`", "found 0 leaks in these 6 records", "## Decontamination", "1 records quote files under a `third_party`",
        ):
            self.assertIn(text, card)
        self.assertEqual(make_charts.public_problems("card", card), [])
        code, output = self.pack("--s1-file", first)
        self.assertEqual((code, "out is not empty" in output), (2, True), output)

    def test_only_the_first_file_is_needed(self) -> None:
        code, output = self.pack("--s1-file", self.lines("s1.jsonl", [self.record(1)]))
        self.assertEqual(code, 0, output)
        self.assertFalse((self.out / "train_s3_r1.jsonl").exists())
        self.assertNotIn("s3_r1", (self.out / "DATASET_CARD.md").read_text(encoding="utf-8"))

    def test_what_must_not_be_published_is_refused(self) -> None:
        clean, dev = self.record(1), load_frozen("dev_150").rows[0]
        private = bytes.fromhex("2f6f70742f64655f6c61622f78").decode()

        def answer(text: str) -> dict:
            return self.record(2, messages=[{"role": "assistant", "content": text}])

        for pattern, record in (
            ("train_s1.jsonl:2: legacy project name", answer(f"see {WORDS['legacy project name']}")),
            ("train_s1.jsonl:2: other fine-tune name", answer(f"see {WORDS['other fine-tune name']}")),
            ("train_s1.jsonl:2: private path", answer(f"see {private}")),
            ("train_s1.jsonl:2: authorship note", answer(f"see\n{WORDS['authorship note']}-generated")),  # only visible once decoded
            ("train_s1.jsonl:2: names a teacher model", self.record(2, teacher_model="another-model")),
            ("train_s1.jsonl: [1-9][0-9]* leaks", self.record(2, name=dev["name"], signature=dev["signature"], path=dev["path"], repo="rattle")),
            ("train_s1.jsonl:2: a record needs a bucket", {"messages": clean["messages"]}),
        ):
            with self.subTest(pattern=pattern):
                code, output = self.pack("--s1-file", self.lines("s1.jsonl", [clean, record]))
                self.assertEqual(code, 2, output)
                self.assertRegex(output, pattern)
                self.assertFalse(self.out.exists())
        with self.subTest("a later file"):
            code, output = self.pack("--s1-file", self.lines("s1.jsonl", [clean]), "--s3-file", self.lines("r.jsonl", [answer(f"see {private}")]))
            self.assertEqual((code, "train_s3_r1.jsonl:1: private path" in output, self.out.exists()), (2, True, False), output)
        with self.subTest("another manifest"):
            manifest = {"train_sha256": "0" * 64, "records": 1, "buckets": {"pure_antt": {"count": 1}}, "tokens": {"total": 1}}
            code, output = self.pack("--s1-file", self.lines("s1.jsonl", [clean]), "--s1-manifest", self.save("m.json", manifest))
            self.assertEqual((code, "describes another file" in output, self.out.exists()), (2, True, False), output)


class GateTests(unittest.TestCase):
    def test_each_banned_word_is_found_with_its_line(self) -> None:
        for rule, word in WORDS.items():
            for text in (word, word.lower(), word.upper()):
                self.assertIn(f"card:2: {rule}", make_charts.public_problems("card", f"fine\nabout {text} here"))

    def test_published_baselines_and_ordinary_words_pass(self) -> None:
        text = (
            "ProofBench, GPT-5.6 Luna, anthropics/rattle, fwmu/rat-sdk, RattleBench-1000, a Solana console with a protocol, "
            "attempt 1 comes first. A model for Rattle. It is solved again."
        )
        self.assertEqual(make_charts.public_problems("card", text), [])

    def test_the_new_files_pass_the_hygiene_check(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            for name in OWN_FILES:
                source = REPO_ROOT / name
                self.assertEqual(list(hygiene_check.scan_text(name, source.read_text(encoding="utf-8"))), [])
                target = Path(folder, name)
                target.parent.mkdir(exist_ok=True)
                target.write_bytes(source.read_bytes())
            done = subprocess.run([sys.executable, "-B", str(REPO_ROOT / "scripts" / "hygiene_check.py"), folder], capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout.strip()), (0, "hygiene: 0 violations"))


if __name__ == "__main__":
    unittest.main()
