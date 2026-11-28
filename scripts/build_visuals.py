#!/usr/bin/env python3
"""Render every animated scene twice: an mp4 for the web, a storyboard for print.

One authored scene, three correct outputs:

    manim/scenes/part01_descent.py   ->  docs/assets/anim/part01_descent.mp4
                                     ->  docs/assets/figures/part01_descent.png

The mp4 is what the hosted reader plays. The PNG is a strip of the scene's key
frames, numbered, which is what the EPUB and the PDF show and what you can copy
onto paper. Nothing is authored twice, so the two cannot drift.

A scene module declares what to render:

    ANIMATIONS = {
        "GradientDescentBowl": {
            "slug": "part01_descent",
            "beats": [1.0, 3.5, 6.0, 9.0],   # seconds to grab for the storyboard
            "cols": 4,                        # storyboard columns (default 4)
            "caption": "One step of gradient descent.",
        },
    }

`beats` is read with ast, so discovery never imports manim. Omit it and the
script samples evenly, which usually lands mid-transition, so declare it.

    python3 scripts/build_visuals.py              # everything that is stale
    python3 scripts/build_visuals.py part01       # only matching slugs
    python3 scripts/build_visuals.py --force      # ignore mtimes
    python3 scripts/build_visuals.py --list       # what is declared
"""

from __future__ import annotations

import argparse
import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCENES = ROOT / "manim" / "scenes"
ANIM_OUT = ROOT / "docs" / "assets" / "anim"
FIG_OUT = ROOT / "docs" / "assets" / "figures"
SNIP_OUT = ROOT / "snippets" / "anim"
WORK = ROOT / "manim" / "media"

# One line in a chapter pulls in the block below:
#     --8<-- "snippets/anim/<slug>.md"
# mkdocs and the EPUB/PDF builder both expand it. The builder then swaps the
# whole <figure> for the storyboard image, since a <video> prints as nothing.
SNIPPET_TEMPLATE = """<figure class="anim" id="anim-{slug}">
<video controls loop muted playsinline preload="metadata"
       poster="../assets/figures/{slug}.png">
<source src="../assets/anim/{slug}.mp4" type="video/mp4">
<img src="../assets/figures/{slug}.png" alt="{alt}">
</video>
<figcaption><strong>Watch it.</strong> {caption}
<a href="../assets/figures/{slug}.png">Still frames, for copying into notes</a>.</figcaption>
</figure>
"""

# 720p30 is enough for a diagram, and keeps a ten-second clip in the hundreds of
# kilobytes so the whole set fits in one artifact publish.
QUALITY = "-qm"
PY_BIN = sys.executable

PANEL_GAP = 16
PANEL_BG = (255, 255, 255)
PANEL_RULE = (200, 200, 200)


def declared() -> list[dict]:
    """Every animation declared across the scene modules, via ast."""
    out: list[dict] = []
    for path in sorted(SCENES.glob("*.py")):
        if path.name.startswith("_"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if "ANIMATIONS" not in names:
                continue
            try:
                spec = ast.literal_eval(node.value)
            except ValueError:
                print(f"  ! {path.name}: ANIMATIONS is not a literal, skipped", file=sys.stderr)
                continue
            for scene, cfg in spec.items():
                entry = dict(cfg)
                entry["module"] = path
                entry["scene"] = scene
                entry.setdefault("slug", f"{path.stem}_{scene.lower()}")
                entry.setdefault("cols", 4)
                entry.setdefault("beats", None)
                entry.setdefault("caption", "")
                out.append(entry)
    return out


def stale(entry: dict) -> bool:
    mp4 = ANIM_OUT / f"{entry['slug']}.mp4"
    png = FIG_OUT / f"{entry['slug']}.png"
    if not mp4.is_file() or not png.is_file():
        return True
    src = max(entry["module"].stat().st_mtime, (SCENES / "_style.py").stat().st_mtime)
    return src > min(mp4.stat().st_mtime, png.stat().st_mtime)


def render(entry: dict) -> Path:
    """Render the scene to mp4 and return the path manim wrote."""
    cmd = [PY_BIN, "-m", "manim", QUALITY, "--format=mp4", "--media_dir", str(WORK),
           "--disable_caching", str(entry["module"]), entry["scene"]]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-25:])
        raise SystemExit(f"manim failed for {entry['scene']}:\n{tail}")
    found = sorted(WORK.rglob(f"{entry['scene']}.mp4"), key=lambda p: p.stat().st_mtime)
    if not found:
        raise SystemExit(f"manim reported success but wrote no mp4 for {entry['scene']}")
    return found[-1]


def duration(mp4: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(mp4)],
        capture_output=True, text=True, check=True).stdout.strip()
    return float(out)


def grab(mp4: Path, when: float, dest: Path) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-ss", f"{when:.3f}", "-i", str(mp4),
         "-frames:v", "1", str(dest)], check=True)


def storyboard(mp4: Path, entry: dict, dest: Path, tmp: Path) -> None:
    """Tile the scene's key frames into one numbered strip."""
    from PIL import Image, ImageDraw

    total = duration(mp4)
    beats = entry["beats"]
    if beats in (None, "auto", []):
        # A scene that calls self.mark() reports exactly where its frames settle,
        # which beats guessing timestamps and re-rendering to check.
        reported = WORK / "beats" / f"{entry['scene']}.json"
        if reported.is_file():
            marks = json.loads(reported.read_text(encoding="utf-8"))
            beats = [m["t"] for m in marks]
            entry.setdefault("_labels", [m["label"] for m in marks])
    if not beats:
        n = min(entry["cols"], 4)
        beats = [total * (i + 0.9) / n for i in range(n)]
    beats = [min(max(b, 0.0), max(total - 0.05, 0.0)) for b in beats]

    frames = []
    for i, when in enumerate(beats):
        f = tmp / f"beat{i}.png"
        grab(mp4, when, f)
        frames.append(Image.open(f).convert("RGB"))

    cols = min(entry["cols"], len(frames))
    rows = (len(frames) + cols - 1) // cols
    w, h = frames[0].size
    sheet = Image.new("RGB", (cols * w + (cols + 1) * PANEL_GAP,
                              rows * h + (rows + 1) * PANEL_GAP), PANEL_BG)
    draw = ImageDraw.Draw(sheet)
    for i, frame in enumerate(frames):
        r, c = divmod(i, cols)
        x = PANEL_GAP + c * (w + PANEL_GAP)
        y = PANEL_GAP + r * (h + PANEL_GAP)
        sheet.paste(frame, (x, y))
        draw.rectangle([x, y, x + w - 1, y + h - 1], outline=PANEL_RULE, width=2)
        # A number per panel, so a caption can say "panel 3" and print readers
        # can follow the order without the motion.
        draw.ellipse([x + 10, y + 10, x + 46, y + 46], fill=(30, 30, 30))
        draw.text((x + 24, y + 20), str(i + 1), fill=(255, 255, 255))
    # 1800 px wide keeps the strip sharp at the reader's 72 rem breakout width
    # without making the PDF enormous.
    if sheet.width > 1800:
        sheet = sheet.resize((1800, round(sheet.height * 1800 / sheet.width)), Image.LANCZOS)
    sheet.save(dest)


def write_snippet(entry: dict) -> None:
    """The include a chapter uses, generated so caption and slug cannot drift."""
    SNIP_OUT.mkdir(parents=True, exist_ok=True)
    caption = entry["caption"].strip() or "Animated walkthrough."
    alt = caption.replace('"', "'")
    (SNIP_OUT / f"{entry['slug']}.md").write_text(
        SNIPPET_TEMPLATE.format(slug=entry["slug"], caption=caption, alt=alt),
        encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("filter", nargs="?", default="", help="only slugs containing this")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--beats-only", action="store_true",
                    help="rebuild storyboards from the existing mp4s. Choosing "
                         "beats is iterative and re-rendering a scene to move a "
                         "timestamp wastes minutes.")
    args = ap.parse_args()

    entries = [e for e in declared() if args.filter in e["slug"]]
    if args.list:
        for e in entries:
            print(f"{e['slug']:40s} {e['module'].name}::{e['scene']}")
        print(f"\n{len(entries)} animations declared")
        return 0
    if not entries:
        print("nothing declared matching that filter", file=sys.stderr)
        return 1

    ANIM_OUT.mkdir(parents=True, exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    tmp = WORK / "_beats"
    tmp.mkdir(parents=True, exist_ok=True)

    built = skipped = 0
    for e in entries:
        dest_mp4 = ANIM_OUT / f"{e['slug']}.mp4"
        if args.beats_only:
            if not dest_mp4.is_file():
                print(f"  ! {e['slug']}: no mp4 yet, render it first", file=sys.stderr)
                skipped += 1
                continue
            print(f"→ {e['slug']}  (storyboard only)")
            storyboard(dest_mp4, e, FIG_OUT / f"{e['slug']}.png", tmp)
            write_snippet(e)
            print(f"   png {(FIG_OUT / (e['slug'] + '.png')).stat().st_size / 1e3:.0f} kB"
                  f"   (clip is {duration(dest_mp4):.1f}s)")
            built += 1
            continue
        if not args.force and not stale(e):
            skipped += 1
            continue
        print(f"→ {e['slug']}  ({e['module'].name}::{e['scene']})")
        mp4 = render(e)
        shutil.copy(mp4, dest_mp4)
        storyboard(mp4, e, FIG_OUT / f"{e['slug']}.png", tmp)
        write_snippet(e)
        print(f"   mp4 {dest_mp4.stat().st_size / 1e3:.0f} kB   "
              f"png {(FIG_OUT / (e['slug'] + '.png')).stat().st_size / 1e3:.0f} kB")
        built += 1

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{built} built, {skipped} already current")
    return 0


if __name__ == "__main__":
    sys.exit(main())
