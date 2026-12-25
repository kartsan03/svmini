"""Render the terminal demo from a recorded run of `svmini prove`: MP4, GIF and a thumbnail.

    llama-server -m SVMini-4B-v2-Q4_K_M-imatrix.gguf -c 8192 -np 1 &
    svmini prove proofs/curve/proofs/Lib.antt --server-pid $! --trace trace.json
    python3 scripts/render_demo_video.py --trace trace.json --file proofs/curve/proofs/Lib.antt \
        --model SVMini-4B-v2-Q4_K_M-imatrix.gguf --out-dir demo

`svmini prove` asks a running `llama-server` and loads no weights itself. So the command on the screen is `svmini prove FILE`, without the
two flags that only record the run, and the title of the window names the server and its GGUF file.

Everything on the screen after the command comes from the trace: goals, splits, the number of checks, the clock and the memory.
The trace holds the memory in MiB. The video shows it in GB of 10^9 bytes, like the charts and the model card.
The run is shown faster than it was, so the clock shows the time of the run and the bar says that this is a time lapse. A trace
that does not end in a verified file is refused, and so is one that did not measure the memory of the model server.

The trace holds only the name of the file, not its folder. So `--file` must be the path of the file that was proved, and not that
of a larger file from which it was taken: `svmini prove` cannot check a file that imports modules which Rattle generates.

`--frames-only` writes every frame as PNG and no video, `--dry-run-frames N` only N of them, evenly spread. Both write
`frames.json` with the state of each frame and need no ffmpeg. The video needs ffmpeg: `--ffmpeg`, $SVMINI_FFMPEG, the one on
the PATH, or the package `imageio-ffmpeg`. Pillow is always needed. Exit code 0 means rendered, 2 means refused.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any, NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
for entry in (REPO_ROOT, REPO_ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from make_charts import Fonts, Image, ImageDraw, Refused, require_public

WIDTH, HEIGHT, FPS, SECONDS = 1280, 720, 30, 15.0
TRACE_SCHEMA = "svmini.prove_trace.v1"
VIDEO, GIF, THUMBNAIL = "demo_prove_cpu.mp4", "demo_prove_cpu.gif", "demo_thumbnail.png"
GIF_WIDTH, GIF_FPS = 960, 12

GROUND, BAR, EDGE = "#0D1117", "#161B22", "#30363D"
TEXT, DIM, GREEN, RED, CYAN = "#E6EDF3", "#8B949E", "#3FB950", "#F85149", "#79C0FF"
KEYWORD, NUMBER, HOLE, NAME = "#FF7B72", "#A5D6FF", "#FFA657", "#D2A8FF"

# Shares of the video. The search gets what lies between the command and the verdict.
TYPE_FROM, TYPE_TO, SEARCH_FROM, SEARCH_TO, VERDICT_AT = 0.03, 0.17, 0.20, 0.76, 0.79

Spans = tuple[tuple[str, str], ...]  # text and color

_TOKEN = re.compile(
    r"(?P<hole>\?\w*)|(?P<number>\b\d+\b)|(?P<word>[A-Za-z_][\w'-]*(?:\.[\w-]+)*)|(?P<sign>[⊢λ→≡∙↦∘×])|(?P<rest>.)", re.S
)
_KEYWORDS = {"let", "in", "omega", "only", "elim", "record", "simp", "rw", "grind", "grind_qf", "refl", "subst", "from", "use", "λ"}


def highlight(term: str) -> Spans:
    """An AnTT term or goal in colors."""
    spans: list[tuple[str, str]] = []
    for match in _TOKEN.finditer(re.sub(r"\s+", " ", term).strip()):
        text, kind = match.group(), match.lastgroup
        color = {"hole": HOLE, "number": NUMBER, "sign": CYAN}.get(kind, TEXT)
        if kind == "word" and text in _KEYWORDS:
            color = KEYWORD
        elif kind == "word" and ("-" in text or "_" in text):
            color = NAME
        if spans and spans[-1][1] == color:
            spans[-1] = spans[-1][0] + text, color
        else:
            spans.append((text, color))
    return tuple(spans)


# ---- from the trace to a list of moments


@dataclass(frozen=True)
class State:
    """What the terminal shows."""

    typed: int = 0  # characters of the command
    lines: tuple[Spans, ...] = ()
    activity: str = ""
    checks: int = 0
    clock: float = 0.0  # seconds of the recorded run
    verified: bool = False


class Moment(NamedTuple):
    clock: float
    state: State


def load_trace(path: Path) -> dict[str, Any]:
    trace = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(trace, dict) or trace.get("schema") != TRACE_SCHEMA:
        raise Refused(f"{path.name} is no trace of `svmini prove` ({TRACE_SCHEMA})")
    if trace["verified"] is not True or trace["status"] != "accepted" or not all(hole["solved"] for hole in trace["holes"]):
        raise Refused(f"{path.name}: the run did not end in a verified file (status {trace['status']}), so there is nothing to show")
    if not trace["holes"] or any(not hole["trace"] for hole in trace["holes"]):
        raise Refused(f"{path.name} records no search")
    if trace["peak_rss_includes_server"] is not True:
        raise Refused(f"{path.name}: the memory of the model server was not measured. Record the run again with --server-pid")
    return trace


def moments(trace: Mapping[str, Any]) -> list[Moment]:
    """Every change on the screen between the command and the verdict, at its time in the recorded run."""
    found: list[Moment] = []
    lines: list[Spans] = []
    began, used, total = 0.0, 0, len(trace["holes"])

    def show(event: Mapping[str, Any], activity: str) -> None:
        clock = max(began + event["t"], found[-1].clock if found else 0.0)
        found.append(Moment(clock, State(lines=tuple(lines), activity=activity, checks=used + event["checks"], clock=clock)))

    def tree(level: int, last: bool = False) -> tuple[str, str]:
        return "│  " * level + ("└─ " if last else "├─ "), DIM

    for index, hole in enumerate(trace["holes"], 1):
        lines.append(((f"[hole {index}/{total}] ", DIM), (hole["task_id"], TEXT), ("  ?", HOLE)))
        open_at: dict[tuple[int, str], int] = {}  # the line of each inner hole that is being solved
        for event in hole["trace"]:
            kind, depth, activity = event["event"], event.get("depth", 0), "asking the model"
            place = depth, event.get("hole", "")
            if kind == "goal":
                lines.append((("goal ", DIM), ("⊢ ", CYAN), *highlight(event["goal"])))
            elif kind == "asked":
                activity = f"checking {event['answers']} answer{'s' * (event['answers'] != 1)}"
            elif kind == "decompose":
                holes = ", ".join(f"?{name.lstrip('?')}" for name in event["holes"])
                lines.append((tree(2 * depth), ("decompose ", TEXT), (holes, HOLE), (" (typechecked)  ", GREEN), *highlight(event["term"])))
            elif kind == "subhole":
                open_at[place] = len(lines)
                lines.append((tree(2 * depth - 1, event["last"]), (f"{event['hole']} ", HOLE), ("⊢ ", CYAN), *highlight(event["goal"])))
            elif kind in ("subhole_closed", "subhole_failed") and place in open_at:
                sign = ("✓ ", GREEN) if kind == "subhole_closed" else ("✗ ", RED)
                row = open_at[place]
                lines[row] = (*lines[row][:2], sign, *(span for span in lines[row][2:] if span[0] not in ("✓ ", "✗ ")))
            elif kind == "refused":
                activity = "refused by the checker, trying again"
            elif kind == "backtrack":
                lines.append((tree(2 * depth), ("backtrack", DIM)))
            elif kind == "closed" and event["repair"]:
                lines.append((tree(2 * depth), ("repaired after the checker's error", TEXT)))
            elif kind == "hole_done":
                activity = "antt check --no-cache" if index == total else "next hole"
                lines.append((tree(0, True), ("✓ closed", GREEN), (f" · {event['checks']} checks · {event['elapsed_s']:.1f} s", DIM)))
            show(event, activity)
        began += hole["elapsed_s"]
        used += hole["antt_checks_used"]
    if used > trace["antt_checks_used"] or found[-1].clock > trace["elapsed_s"] + 0.5:
        raise Refused("the holes of the trace use more checks or time than the whole run")
    return found


class Timeline:
    """Which state belongs to which second of the video."""

    def __init__(self, trace: Mapping[str, Any], command: str, seconds: float) -> None:
        self.command, self.seconds = command, seconds
        self.steps = moments(trace)
        self.end = State(
            lines=self.steps[-1].state.lines, checks=trace["antt_checks_used"], clock=trace["elapsed_s"], verified=True, typed=len(command)
        )
        # Long waits for the model are cut, and quick steps last long enough to be read.
        gaps = [now.clock - before.clock for before, now in zip(self.steps, self.steps[1:])]
        middle = sorted(gaps)[len(gaps) // 2] if gaps else 0.0
        weights = [min(max(gap, 0.5 * middle), 2 * middle) + 1e-3 for gap in gaps]
        begin, length = SEARCH_FROM * seconds, (SEARCH_TO - SEARCH_FROM) * seconds
        self.starts = [begin]
        for weight in weights:
            self.starts.append(self.starts[-1] + length * weight / sum(weights))

    def at(self, second: float) -> State:
        share = second / self.seconds
        if share >= VERDICT_AT:
            return self.end
        typed = round(len(self.command) * min(1.0, max(0.0, (share - TYPE_FROM) / (TYPE_TO - TYPE_FROM))))
        if second < self.starts[0]:
            return State(typed=typed)
        place = max(number for number, start in enumerate(self.starts) if start <= second)
        step, until = self.steps[place], VERDICT_AT * self.seconds
        after = self.end.clock
        if place + 1 < len(self.steps):
            until, after = self.starts[place + 1], self.steps[place + 1].clock
        passed = (second - self.starts[place]) / max(until - self.starts[place], 1e-9)
        return replace(step.state, typed=typed, clock=step.clock + max(0.0, after - step.clock) * min(1.0, passed))

    def frames(self, fps: int) -> Iterator[tuple[int, float, State]]:
        for number in range(round(self.seconds * fps)):
            yield number, number / fps, self.at(number / fps)


# ---- drawing

PAD, TOP, FOOT = 36, 48, 84
VERDICT = 110  # what the last line needs above the bar
SIZES = range(26, 19, -1)


class Screen:
    def __init__(self, trace: Mapping[str, Any], title: str, command: str, seconds: float, fonts: Fonts) -> None:
        """The text is as large as the finished run allows, because the video is mostly seen on a phone."""
        self.title, self.command, self.fonts = title, command, fonts
        self.memory = f"{trace['peak_rss_mb'] * 2**20 / 1e9:.1f} GB"  # the trace counts in MiB
        self.lapse = trace["elapsed_s"] > seconds
        lines = moments(trace)[-1].state.lines
        widest = max(len(command) + 3, *(sum(len(text) for text, _ in line) for line in lines))
        for self.size in SIZES:
            self.leading = round(1.5 * self.size)
            self.cell = fonts.pieces("0", "mono", False, self.size)[0][0].getlength("0")
            self.columns = int((WIDTH - 2 * PAD) / self.cell)
            if widest <= self.columns and len(lines) + 1 <= self._room(VERDICT):
                break
        self.strip = lru_cache(maxsize=512)(self._strip)
        self.background = self._background()

    def _room(self, below: int) -> int:
        """How many lines fit above `below` pixels over the bar."""
        return (HEIGHT - FOOT - below - TOP - 18) // self.leading

    def _text(self, draw: Any, x: float, y: float, text: str, color: str, size: int, bold: bool = False, mono: bool = True) -> float:
        """Draw with the baseline at `y`. Returns where the text ends."""
        for font, run in self.fonts.pieces(text, "mono" if mono else "sans", bold, size):
            draw.text((x, y), run, font=font, fill=color, anchor="ls")
            x += font.getlength(run)
        return x

    def _background(self) -> Any:
        image = Image.new("RGB", (WIDTH, HEIGHT), GROUND)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, WIDTH, TOP), fill=BAR)
        draw.line((0, TOP, WIDTH, TOP), fill=EDGE)
        dots = Image.new("RGB", (100 * 4, TOP * 4), BAR)  # drawn larger, as Pillow does not smooth circles
        for place, color in enumerate(("#FF5F57", "#FEBC2E", "#28C840")):
            ImageDraw.Draw(dots).circle((80 + 88 * place, TOP * 2), 25, fill=color)
        image.paste(dots.resize((100, TOP - 1), Image.Resampling.LANCZOS), (8, 0))
        width = sum(font.getlength(run) for font, run in self.fonts.pieces(self.title, "mono", False, 17))
        self._text(draw, (WIDTH - width) / 2, 31, self.title, DIM, 17)
        draw.rectangle((0, HEIGHT - FOOT, WIDTH, HEIGHT), fill=BAR)
        draw.line((0, HEIGHT - FOOT, WIDTH, HEIGHT - FOOT), fill=EDGE)
        return image

    def _strip(self, spans: Spans) -> Any:
        """One line of the terminal, cut to its width. Every character has its cell, so that the tree keeps its shape."""
        image = Image.new("RGB", (WIDTH - PAD, self.leading), GROUND)
        draw = ImageDraw.Draw(image)
        cells = [(character, color) for text, color in spans for character in text]
        if len(cells) > self.columns:
            cells = [*cells[: self.columns - 1], ("…", DIM)]
        for column, (character, color) in enumerate(cells):
            if character in "│├└─":  # as lines, so that they join from row to row
                x, middle = round((column + 0.5) * self.cell), self.leading // 2
                if character != "─":
                    draw.line((x, 0, x, middle if character == "└" else self.leading), fill=EDGE, width=2)
                if character != "│":
                    draw.line((round(column * self.cell) if character == "─" else x, middle, round((column + 1) * self.cell), middle), fill=EDGE, width=2)
            elif character != " ":
                font = self.fonts.pieces(character, "mono", False, self.size)[0][0]
                draw.text((round(column * self.cell), round(1.1 * self.size)), character, font=font, fill=color, anchor="ls")
        return image

    def draw(self, state: State, second: float) -> Any:
        image = self.background.copy()
        draw = ImageDraw.Draw(image)
        blink = int(second * 2) % 2 == 0
        typing = state.typed < len(self.command) or not state.lines
        cursor = (("█", TEXT),) if typing and (blink or 0 < state.typed < len(self.command)) else ()
        rows: list[Spans] = [(("$ ", GREEN), (self.command[: state.typed], TEXT), *cursor), *state.lines]
        if state.activity:
            spinner = "|/-\\"[int(second * 8) % 4]
            rows.append(((f"{spinner} ", CYAN), (state.activity, DIM)))
        room = self._room(VERDICT if state.verified else 14)
        if len(rows) > room:  # the command stays, as in a terminal that has scrolled the rest away
            rows = [rows[0], (("…", DIM),), *rows[len(rows) - room + 2 :]]
        for place, spans in enumerate(rows):
            image.paste(self.strip(spans), (PAD, TOP + 18 + self.leading * place))

        if state.verified:
            box = (PAD, HEIGHT - FOOT - 92, WIDTH - PAD, HEIGHT - FOOT - 20)
            draw.rounded_rectangle(box, 10, fill="#12261E", outline=GREEN, width=2)
            text, size = "✓ 0 holes · antt check --no-cache exit 0 · 0 axioms", 30
            width = sum(font.getlength(run) for font, run in self.fonts.pieces(text, "mono", True, size))
            self._text(draw, (WIDTH - width) / 2, box[1] + 47, text, GREEN, size, bold=True)

        facts = [("CPU RAM (peak)", self.memory), ("antt checks", str(state.checks)), ("elapsed", f"{state.clock:.1f} s")]
        for place, (label, value) in enumerate(facts):
            x = PAD + 230 * place
            self._text(draw, x, HEIGHT - 53, label, DIM, 15, mono=False)
            self._text(draw, x, HEIGHT - 20, value, TEXT, 26, bold=True)
        note = "time lapse of a recorded run" if self.lapse else "recorded run"
        width = sum(font.getlength(run) for font, run in self.fonts.pieces(note, "sans", False, 16))
        self._text(draw, WIDTH - PAD - width, HEIGHT - 36, note, DIM, 16, mono=False)
        return image


def words_of(timeline: Timeline, title: str) -> str:
    """All that the video says, for the check of what may be published."""
    shown = dict.fromkeys("".join(text for text, _ in line) for step in timeline.steps for line in step.state.lines)
    return "\n".join([title, timeline.command, *shown])


# ---- files


def find_ffmpeg(given: Path | None = None) -> str:
    for candidate in (given, os.environ.get("SVMINI_FFMPEG"), "ffmpeg"):
        if candidate and (found := shutil.which(str(candidate))):
            return found
        if given:
            break
    if given is None:
        try:
            from imageio_ffmpeg import get_ffmpeg_exe

            return get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            pass
    raise FileNotFoundError("no ffmpeg: give --ffmpeg or $SVMINI_FFMPEG, install imageio-ffmpeg, or use --frames-only")


def encode(ffmpeg: str, screen: Screen, timeline: Timeline, fps: int, out_dir: Path) -> None:
    """Pipe the frames into an H.264 file, and make the GIF from that. No name of a tool or path gets into the files."""
    quiet = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    clean = ["-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact"]
    video = out_dir / VIDEO
    process = subprocess.Popen(
        [*quiet, "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
         "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", *clean, str(video)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        for _, second, state in timeline.frames(fps):
            process.stdin.write(screen.draw(state, second).tobytes())
    except BrokenPipeError:
        pass  # ffmpeg has stopped, and says why below
    _, error = process.communicate()
    if process.returncode:
        raise RuntimeError(f"ffmpeg failed: {error.decode(errors='replace').strip()[-600:]}")
    palette = (
        f"fps={min(fps, GIF_FPS)},scale={GIF_WIDTH}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];"
        "[b][p]paletteuse=dither=none:diff_mode=rectangle"
    )
    done = subprocess.run([*quiet, "-i", str(video), "-filter_complex", palette, *clean, str(out_dir / GIF)], capture_output=True)
    if done.returncode:
        raise RuntimeError(f"ffmpeg failed: {done.stderr.decode(errors='replace').strip()[-600:]}")


def write_frames(screen: Screen, timeline: Timeline, fps: int, out_dir: Path, wanted: int | None) -> list[dict[str, Any]]:
    """All frames, or `wanted` of them from the first to the last, with a list of what they show."""
    everything = list(timeline.frames(fps))
    if wanted is not None:
        last = len(everything) - 1
        everything = [everything[place] for place in sorted({round(last * number / max(1, wanted - 1)) for number in range(wanted)})]
    folder = out_dir / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, second, state in everything:
        name = f"frame_{number:05d}.png"
        screen.draw(state, second).save(folder / name)
        rows.append({
            "file": name, "t": round(second, 3), "typed": timeline.command[: state.typed],
            "lines": ["".join(text for text, _ in line) for line in state.lines], "antt_checks": state.checks,
            "elapsed_s": round(state.clock, 1), "verified": state.verified,
        })
    (folder / "frames.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trace", "--json-trace", type=Path, required=True, help="written by `svmini prove --trace`")
    parser.add_argument("--file", help="the proof file as the command names it (default: its name in the trace)")
    parser.add_argument("--model", default="SVMini-4B-v2-Q4_K_M-imatrix.gguf",
                        help="the GGUF file that llama-server had loaded, for the title of the window (default: %(default)s)")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=SECONDS, help="seconds (default: %(default)s)")
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument("--frames-only", action="store_true", help="write all frames as PNG, and no video")
    parser.add_argument("--dry-run-frames", type=int, metavar="N", help="write N frames as PNG, and no video")
    parser.add_argument("--ffmpeg", type=Path)
    parser.add_argument("--font-dir", type=Path, help="folder with .ttf files of JetBrains Mono or Geist Mono")
    args = parser.parse_args(argv)
    if args.duration <= 0 or args.fps < 1 or (args.dry_run_frames is not None and args.dry_run_frames < 1):
        parser.error("--duration, --fps and --dry-run-frames must be positive")
    try:
        if Image is None:
            raise Refused("Pillow is not installed")
        trace = load_trace(args.trace)
        file = args.file or trace["file"]
        if Path(file).name != trace["file"]:
            raise Refused(f"--file {file}: the trace is of {trace['file']}")
        command = f"svmini prove {file}"
        title = f"svmini prove · llama-server -m {args.model} · CPU only"
        timeline = Timeline(trace, command, args.duration)
        require_public({"demo": words_of(timeline, title)})
        screen = Screen(trace, title, command, args.duration, Fonts(args.font_dir))
        dry = args.frames_only or args.dry_run_frames is not None
        ffmpeg = "" if dry else find_ffmpeg(args.ffmpeg)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if dry:
            rows = write_frames(screen, timeline, args.fps, args.out_dir, args.dry_run_frames)
            print(f"{len(rows)} frames in {args.out_dir / 'frames'}")
        else:
            encode(ffmpeg, screen, timeline, args.fps, args.out_dir)
            print(args.out_dir / VIDEO, args.out_dir / GIF, sep="\n")
        screen.draw(timeline.end, 0).save(args.out_dir / THUMBNAIL, optimize=True)
        print(args.out_dir / THUMBNAIL)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"render_demo_video: {type(error).__name__}: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
