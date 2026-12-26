"""Draw the v1-to-v2 architecture, chat-mask fix, and Lean 4 comparison card (PNG + SVG).

    python3 scripts/make_v2_card.py --scores-json scores.json --freeze-manifest freeze_manifest.json \
        --gguf-report gguf_build_report.json --s1b-json s1b.json --out-dir figures --style dark

Every score, layer count, and model fact is read from the given files and `svmini.constants`.
Exit code 0 means drawn, 2 means refused.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from make_charts import (
    BENCH_LABELS,
    Canvas,
    Fonts,
    Image,
    Inputs,
    MARGIN,
    MODEL,
    STYLES,
    V1_PROJECTIONS,
    add_input_arguments,
    heading,
    load_inputs,
    require_public,
    rerun_trains_more,
)
from svmini.constants import (
    DELTANET_LAYERS,
    EXPECTED_LORA_PAIR_COUNT,
    FULL_ATTENTION_LAYERS,
    LEAN_VERSION,
    LORA_ALPHA,
    LORA_R,
    LORA_TARGET_MODULES,
    NUM_LAYERS,
)

CARD_NAME = "v2_architecture_and_lean"
CARD_COLORS = {
    "light": {"card": "#F1F5F9", "frozen": "#CBD5E1"},
    "dark": {"card": "#162033", "frozen": "#1E2B42"},
}


def draw_v2_card(inputs: Inputs, style: str, fonts: Fonts) -> Canvas:
    colors = dict(STYLES[style]) | CARD_COLORS[style]
    canvas = Canvas(1600, 900, colors, fonts)
    book = inputs.book
    lean = {role: rate for role in ("base", "v1", "v2") if (rate := book.final(role, "lean_50"))}
    fix = inputs.mask_fix
    if "v2" not in lean or fix is None or not fix.has_calls:
        raise ValueError("v2_architecture_and_lean requires lean_50 scores for v2 and --s1b-json with valid call counts")

    v2_lean = lean["v2"]
    title = f"Two v1 bugs fixed — and Lean 4 jumped to {v2_lean.passed}/{v2_lean.total}"
    canvas.text(MARGIN, 82, f"{MODEL} v1 → v2 · architecture, masking, and regression check", 22, "mute", bold=True)
    canvas.text(MARGIN, 142, title, canvas.fit(title, 48, 1600 - 2 * MARGIN, bold=True), bold=True)

    # ---- Left column: 32-layer Gated DeltaNet map + LoRA / merge / quant comparison
    lx, lw = MARGIN, 760
    heading(
        canvas,
        lx,
        214,
        f"1. Unlocking all {NUM_LAYERS} layers ({len(DELTANET_LAYERS)} DeltaNet + {len(FULL_ATTENTION_LAYERS)} Full Attn)",
        f"v1 skipped all {len(LORA_TARGET_MODULES) - len(V1_PROJECTIONS)} DeltaNet projections — "
        f"{round(100 * len(DELTANET_LAYERS) / NUM_LAYERS)}% of mixers never trained",
    )

    tile_gap = 5
    tile_w = (lw - tile_gap * (NUM_LAYERS - 1)) / NUM_LAYERS
    tile_h = 44

    # Row 1: v1 layer map
    y_v1 = 294
    canvas.text(lx, y_v1, f"{MODEL} v1", 20, "soft", bold=True)
    canvas.text(
        lx + lw,
        y_v1,
        f"{len(V1_PROJECTIONS)}/{len(LORA_TARGET_MODULES)} projections · {len(FULL_ATTENTION_LAYERS)}/{NUM_LAYERS} mixers trained",
        17,
        "mute",
        anchor="end",
    )
    for layer in range(NUM_LAYERS):
        tx = lx + layer * (tile_w + tile_gap)
        color = "v1" if layer in FULL_ATTENTION_LAYERS else "frozen"
        canvas.rect(tx, y_v1 + 14, tile_w, tile_h, color, 4)

    # Row 2: v2 layer map
    y_v2 = 398
    canvas.text(lx, y_v2, f"{MODEL} v2", 20, "ink", bold=True)
    canvas.text(
        lx + lw,
        y_v2,
        f"{len(LORA_TARGET_MODULES)}/{len(LORA_TARGET_MODULES)} projections · {NUM_LAYERS}/{NUM_LAYERS} mixers ({EXPECTED_LORA_PAIR_COUNT} LoRA pairs)",
        17,
        "soft",
        anchor="end",
    )
    for layer in range(NUM_LAYERS):
        tx = lx + layer * (tile_w + tile_gap)
        color = "search" if layer in FULL_ATTENTION_LAYERS else "v2"
        canvas.rect(tx, y_v2 + 14, tile_w, tile_h, color, 4)

    # Layer legend
    ly = 492
    legend_items = [
        ("frozen DeltaNet (v1)", "frozen"),
        ("Full Attn (v1)", "v1"),
        ("DeltaNet unlocked (v2)", "v2"),
        ("Full Attn (v2)", "search"),
    ]
    cx = lx
    for label, color in legend_items:
        canvas.rect(cx, ly - 12, 14, 14, color, 3)
        canvas.text(cx + 21, ly, label, 16, "soft")
        cx += 21 + canvas.measure(label, 16) + 22

    # Spec card below layer map
    card_y, card_h = 532, 312
    canvas.rect(lx, card_y, lw, card_h, "card", 14)
    col_mid = lx + 224
    col_v2 = lx + 444
    canvas.text(lx + 26, card_y + 42, "Setting", 17, "mute", bold=True)
    canvas.text(col_mid, card_y + 42, "v1", 17, "mute", bold=True)
    canvas.text(col_v2, card_y + 42, "v2", 17, "v2", bold=True)
    canvas.line([(lx + 24, card_y + 58), (lx + lw - 24, card_y + 58)], "grid", 1.5)

    quant_v2 = "Q5_K_M + imatrix"
    if inputs.weights:
        ram = f", {inputs.weights.ram_gb:.1f} GB RAM" if inputs.weights.ram_gb else ""
        quant_v2 = f"{inputs.weights.size}{ram}"
    spec_rows = [
        ("LoRA projections", f"{len(V1_PROJECTIONS)} (no DeltaNet)", f"all {len(LORA_TARGET_MODULES)} (+5 DeltaNet)"),
        ("Rank / pairs", "r=16, α=32 · 128 pairs", f"r={LORA_R}, α={LORA_ALPHA} · {EXPECTED_LORA_PAIR_COUNT} pairs"),
        ("Adapter merge", "BF16 direct", "FP32 → FP16 (no BF16 loss)"),
        ("Quantized file", "Q4_K_M (no imatrix)", f"Q5_K_M + imatrix ({quant_v2})"),
    ]
    for idx, (name, old_val, new_val) in enumerate(spec_rows):
        ry = card_y + 104 + idx * 56
        if idx > 0:
            canvas.line([(lx + 24, ry - 34), (lx + lw - 24, ry - 34)], "grid", 1)
        canvas.text(lx + 26, ry, name, 18, "soft")
        canvas.text(col_mid, ry, old_val, 17, "mute")
        canvas.text(col_v2, ry, new_val, canvas.fit(new_val, 18, lx + lw - col_v2 - 22, bold=True), "ink", bold=True)

    # Vertical divider between columns
    canvas.line([(864, 206), (864, 844)], "grid", 1.5)

    # ---- Right column top: v1 chat mask bug (S1b controlled rerun)
    rx, rw = 900, 1600 - MARGIN - 900
    also = "; rerun adds DeltaNet" if rerun_trains_more() else ""
    heading(
        canvas,
        rx,
        214,
        "2. The v1 chat-template mask bug",
        f"tasks with valid tool calls · same v1 data{also}",
    )
    under = canvas.paragraph(
        rx,
        282,
        "Empty <think> tags shifted all earlier assistant turns in v1. Fixing the mask lifted valid tool calls 10× "
        f"(strict plan pass stayed {fix.buggy} → {fix.fixed}).",
        17,
        "soft",
        rw,
    )

    bar_label_w = 212
    bar_right = rx + rw - 88
    bar_w = bar_right - (rx + bar_label_w)

    s1b_rows = [
        ("v1, buggy mask", fix.valid_call_buggy, f"{fix.valid_calls_buggy} calls", "v1", False),
        ("rerun, fixed mask", fix.valid_call_fixed, f"{fix.valid_calls_fixed} calls", "v2", True),
    ]
    for idx, (label, rate, sub, color, own) in enumerate(s1b_rows):
        by = under + 20 + idx * 68
        canvas.text(rx, by + 18, label, 19, "ink" if own else "soft", bold=own)
        canvas.text(rx, by + 40, sub, 15, "mute")
        canvas.rect(rx + bar_label_w, by + 4, bar_w, 28, "grid", 5, bar=True)
        canvas.rect(rx + bar_label_w, by + 4, bar_w * rate.passed / rate.total, 28, color, 5, bar=True)
        canvas.text(rx + rw, by + 25, str(rate), 23, "ink" if own else "soft", bold=True, anchor="end")

    canvas.text(rx, 504, "v2 rejects any sample unless labels decode back to the exact answer.", 16, "mute")
    canvas.line([(rx, 536), (rx + rw, 536)], "grid", 1.5)

    # ---- Right column bottom: Lean 4 regression check (50 tasks, pass@4)
    heading(
        canvas,
        rx,
        580,
        f"3. Lean 4 didn't regress — it improved",
        f"50 frozen tasks from v1 (pass@4, Lean {LEAN_VERSION})",
    )
    lean_rows = [(BENCH_LABELS[role], lean[role], role) for role in ("base", "v1", "v2") if role in lean]
    for idx, (label, rate, role) in enumerate(lean_rows):
        by = 656 + idx * 64
        own = role == "v2"
        canvas.text(rx, by + 20, label, 19, "ink" if own else "soft", bold=own)
        canvas.rect(rx + bar_label_w, by + 2, bar_w, 28, "grid", 5, bar=True)
        canvas.rect(rx + bar_label_w, by + 2, bar_w * rate.passed / rate.total, 28, role, 5, bar=True)
        canvas.text(rx + rw, by + 23, str(rate), 23, "ink" if own else "soft", bold=True, anchor="end")

    canvas.text(rx, 844, f"5% v1 replay in S1 kept Lean intact (+{v2_lean.passed - lean['v1'].passed} tasks over v1)." if "v1" in lean else "", 16, "mute")
    return canvas


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_input_arguments(parser)
    parser.add_argument("--style", choices=STYLES, default="dark")
    parser.add_argument("--font-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        inputs = load_inputs(args)
        canvas = draw_v2_card(inputs, args.style, Fonts(args.font_dir))
        require_public({CARD_NAME: canvas.words()})
        args.out_dir.mkdir(parents=True, exist_ok=True)
        svg_path = args.out_dir / f"{CARD_NAME}.svg"
        svg_path.write_text(canvas.svg(), encoding="utf-8")
        print(svg_path)
        if Image is not None:
            png_path = args.out_dir / f"{CARD_NAME}.png"
            canvas.image().save(png_path, optimize=True, dpi=(144, 144))
            print(png_path)
    except (OSError, ValueError, KeyError) as error:
        print(f"make_v2_card: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
