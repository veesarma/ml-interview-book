"""Shared look for every animated scene.

The book's 159 matplotlib figures are white-background, tab10-palette, and they
get printed. Animations have to sit next to them in the same chapter and the
same PDF, so they use the same background and the same colours rather than the
dark 3Blue1Brown default.

Import `setup()` at the top of a scene module and call it before the class body
runs, or inherit from `BookScene`, which does it for you.
"""

from __future__ import annotations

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
    """A Scene that renders on white with dark default strokes."""

    def __init__(self, **kwargs) -> None:
        setup()
        super().__init__(**kwargs)
        self.camera.background_color = WHITE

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
