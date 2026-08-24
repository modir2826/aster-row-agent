"""
Renders demo/transcript.txt (plus an eval-suite snippet) into an animated,
terminal-style GIF for the README. Not part of the production agent --
a one-off asset-generation script.
"""
from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 900, 560
FONT_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_SIZE = 15
BG = (13, 17, 23)
FG = (201, 209, 217)
PROMPT_COLOR = (126, 231, 135)
HEADER_COLOR = (88, 166, 255)
LINE_HEIGHT = 19
MARGIN = 18

font = ImageFont.truetype(FONT_PATH, FONT_SIZE)
font_bold = ImageFont.truetype(FONT_PATH.replace("DejaVuSansMono", "DejaVuSansMono-Bold"), FONT_SIZE)


def wrap_line(line: str, width: int = 82) -> list[str]:
    if not line:
        return [""]
    return textwrap.wrap(line, width=width, break_long_words=False, break_on_hyphens=False) or [""]


def render_frame(all_lines: list[tuple[str, tuple, object]], visible_count: int, path: Path) -> None:
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)
    y = MARGIN
    visible = all_lines[:visible_count]
    # Keep only the lines that fit; scroll to show the tail if too long.
    max_lines = (HEIGHT - 2 * MARGIN) // LINE_HEIGHT
    if len(visible) > max_lines:
        visible = visible[-max_lines:]
    for text, color, f in visible:
        draw.text((MARGIN, y), text, font=f, fill=color)
        y += LINE_HEIGHT
    img.save(path)


def build_lines_from_transcript(path: Path) -> list[tuple[str, tuple, object]]:
    lines: list[tuple[str, tuple, object]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("you>"):
            for w in wrap_line(raw):
                lines.append((w, PROMPT_COLOR, font_bold))
        elif raw.startswith("---") and raw.strip("- ").strip():
            lines.append(("", FG, font))
            for w in wrap_line(raw.strip("- ").strip()):
                lines.append((w, HEADER_COLOR, font_bold))
        elif raw.startswith("="):
            continue
        elif raw.startswith("Sources:") or raw.startswith("Source(s):"):
            for w in wrap_line(raw, width=88):
                lines.append((w, (139, 148, 158), font))
        elif raw.startswith("[Recommending"):
            lines.append((raw, (255, 123, 114), font_bold))
        else:
            for w in wrap_line(raw, width=88):
                lines.append((w, FG, font))
    return lines


def build_lines_from_eval(path: Path) -> list[tuple[str, tuple, object]]:
    lines: list[tuple[str, tuple, object]] = [("", FG, font), ("$ python3 -m evaluation.run_eval", PROMPT_COLOR, font_bold), ("", FG, font)]
    for raw in path.read_text(encoding="utf-8").splitlines():
        if "PASS" in raw:
            lines.append((raw, (63, 185, 80), font))
        elif "FAIL" in raw:
            lines.append((raw, (255, 123, 114), font_bold))
        elif raw.startswith("["):
            lines.append((raw, HEADER_COLOR, font_bold))
        elif "passed" in raw:
            lines.append((raw, (63, 185, 80), font_bold))
        else:
            lines.append((raw, FG, font))
    return lines


def main() -> None:
    demo_dir = Path(__file__).parent
    transcript_lines = build_lines_from_transcript(demo_dir / "transcript.txt")
    eval_lines = build_lines_from_eval(demo_dir / "eval_snippet.txt")
    all_lines = transcript_lines + [("", FG, font)] + eval_lines

    frames_dir = demo_dir / "_frames"
    frames_dir.mkdir(exist_ok=True)
    frame_paths = []

    # Reveal lines progressively in chunks (a few lines per frame) so the
    # GIF reads like a live session without needing hundreds of frames.
    step = 3
    counts = list(range(step, len(all_lines) + step, step))
    for i, count in enumerate(counts):
        p = frames_dir / f"frame_{i:04d}.png"
        render_frame(all_lines, count, p)
        frame_paths.append(p)

    # Hold on the final frame a bit longer by repeating it.
    for _ in range(6):
        frame_paths.append(frame_paths[-1])

    frames = [Image.open(p) for p in frame_paths]
    out_path = demo_dir / "demo.gif"
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=90,
        loop=0,
        optimize=True,
    )
    print(f"Wrote {out_path} ({len(frames)} frames)")

    for p in frames_dir.glob("*.png"):
        p.unlink()
    frames_dir.rmdir()


if __name__ == "__main__":
    main()
