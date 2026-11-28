"""Shared look for every animated scene.

The book's 159 matplotlib figures are white-background, tab10-palette, and they
get printed. Animations have to sit next to them in the same chapter and the
same PDF, so they use the same background and the same colours rather than the
dark 3Blue1Brown default.

Import `setup()` at the top of a scene module and call it before the class body
runs, or inherit from `BookScene`, which does it for you.
"""

from __future__ import annotations

import json
from pathlib import Path

from manim import BLACK, WHITE, Scene, Text, VGroup, config

# tab10, so an animation and a matplotlib figure in the same chapter agree.
TAB_BLUE = "#1f77b4"
TAB_ORANGE = "#ff7f0e"
TAB_GREEN = "#2ca02c"
TAB_RED = "#d62728"
TAB_PURPLE = "#9467bd"
TAB_BROWN = "#8c564b"
TAB_GREY = "#7f7f7f"
TAB_CYAN = "#17becf"

PALETTE = [TAB_BLUE, TAB_ORANGE, TAB_GREEN, TAB_RED, TAB_PURPLE, TAB_BROWN]

# Readable when a 1280x720 frame is printed four-up on a page.
TITLE_SIZE = 34
LABEL_SIZE = 26
SMALL_SIZE = 20


def setup() -> None:
    """White background, dark ink, LaTeX available."""
    config.background_color = WHITE


class BookScene(Scene):
    """A Scene that renders on white with dark default strokes.

    Call `self.mark("what this beat shows")` whenever the frame has settled into
    a state worth putting in the storyboard. The scene writes those timestamps
    out when it finishes, and the build script reads them, so storyboard panels
    land on finished frames instead of on guessed timestamps mid-transition.
    """

    def __init__(self, **kwargs) -> None:
        setup()
        super().__init__(**kwargs)
        self.camera.background_color = WHITE
        self._beats: list[dict] = []

    def mark(self, label: str = "") -> None:
        """Record the current time as a storyboard beat."""
        # renderer.time is the elapsed animation time, which is exactly what
        # ffmpeg needs to seek to.
        t = float(getattr(self.renderer, "time", 0.0))
        self._beats.append({"t": round(t, 3), "label": label})

    def tear_down(self) -> None:
        if self._beats:
            out = Path(__file__).resolve().parent.parent / "media" / "beats"
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{type(self).__name__}.json").write_text(
                json.dumps(self._beats, indent=1), encoding="utf-8")
        super().tear_down()

    def ink(self, *mobjects):
        """Force dark stroke and fill on things that default to white."""
        for m in mobjects:
            m.set_color(BLACK)
        return mobjects

    def beat_label(self, n: int, text: str) -> VGroup:
        """A numbered caption, so a storyboard panel is self-explanatory in print."""
        tag = Text(f"{n}", font_size=SMALL_SIZE, color=WHITE)
        body = Text(text, font_size=LABEL_SIZE, color=BLACK)
        return VGroup(tag, body)
