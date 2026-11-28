"""A convolution is one small window of weights, reused everywhere.

The kernel slides, each stop is a multiply-accumulate, and the output shape falls
out of the arithmetic rather than out of a table.
"""

from __future__ import annotations

import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    FadeIn,
    FadeOut,
    MathTex,
    Square,
    Text,
    VGroup,
    Write,
)

from _style import LABEL_SIZE, SMALL_SIZE, TAB_BLUE, TAB_GREEN, TAB_ORANGE, TAB_RED, TITLE_SIZE, BookScene

ANIMATIONS = {
    "ConvolutionSlides": {
        "slug": "part04_convolution",
        "beats": [3.6, 7.0, 10.5, 14.0, 17.5, 23.0],
        "cols": 3,
        "caption": "A 3x3 kernel slides over a 5x5 input. Each stop is one "
                   "multiply-accumulate, and the output is 3x3 because the window "
                   "needs room to sit.",
    },
}

RNG = np.random.default_rng(0)
IMG = RNG.integers(0, 4, size=(5, 5)).astype(float)
KER = np.array([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, -1.0]])  # a vertical edge filter


def grid(values, cell=0.62, fill=None, font=24, stroke=BLACK):
    """A matrix drawn as labelled cells."""
    g = VGroup()
    rows, cols = values.shape
    for r in range(rows):
        for c in range(cols):
            sq = Square(side_length=cell, stroke_color=stroke, stroke_width=1.8,
                        fill_color=fill or "#ffffff",
                        fill_opacity=0.0 if fill is None else 0.35)
            sq.move_to([c * cell, -r * cell, 0])
            txt = MathTex(f"{values[r, c]:.0f}", color=BLACK, font_size=font).move_to(sq)
            g.add(VGroup(sq, txt))
    return g


class ConvolutionSlides(BookScene):
    def construct(self) -> None:
        title = Text("Convolution: one window, reused everywhere",
                     font_size=TITLE_SIZE, color=BLACK).to_edge(UP, buff=0.3)
        self.play(Write(title))

        img = grid(IMG)
        img.move_to([-3.9, -0.3, 0])
        img_cap = Text("input 5x5", font_size=SMALL_SIZE, color=BLACK).next_to(img, UP, buff=0.25)
        ker = grid(KER, cell=0.58, fill=TAB_ORANGE, font=22)
        ker.move_to([0.25, 0.55, 0])
        ker_cap = Text("kernel 3x3", font_size=SMALL_SIZE, color=BLACK).next_to(ker, UP, buff=0.25)
        self.play(Create(img), FadeIn(img_cap))
        self.play(Create(ker), FadeIn(ker_cap))
        self.wait(0.7)

        # Beat 2: the window, sitting on the top-left of the input.
        cell = 0.62
        out = np.zeros((3, 3))
        win = Square(side_length=cell * 3, stroke_color=TAB_RED, stroke_width=4,
                     fill_opacity=0.0)
        origin = img[0][0].get_center()
        win.move_to(origin + np.array([cell, -cell, 0]))
        self.play(Create(win))

        out_grid = VGroup()
        out_cap = Text("output 3x3", font_size=SMALL_SIZE, color=BLACK)
        out_anchor = np.array([3.4, -0.3, 0])
        shell = grid(np.zeros((3, 3)), fill=TAB_GREEN)
        shell.move_to(out_anchor)
        for item in shell:
            item[1].set_opacity(0.0)
        out_cap.next_to(shell, UP, buff=0.25)
        self.play(Create(shell), FadeIn(out_cap))

        mac = MathTex(r"\text{out}_{00} = \sum_{i,j} x_{ij} k_{ij}",
                      color=BLACK, font_size=30).to_edge(DOWN, buff=0.45)
        self.play(Write(mac))

        # Beat 3-5: slide the window, filling the output as it goes.
        for r in range(3):
            for c in range(3):
                patch = IMG[r:r + 3, c:c + 3]
                val = float((patch * KER).sum())
                out[r, c] = val
                target = origin + np.array([(c + 1) * cell, -(r + 1) * cell, 0])
                self.play(win.animate.move_to(target), run_time=0.22)
                idx = r * 3 + c
                num = MathTex(f"{val:.0f}", color=BLACK, font_size=24).move_to(shell[idx][0])
                self.play(FadeIn(num), run_time=0.16)
                out_grid.add(num)
        self.wait(0.8)

        # Beat 6: the shape arithmetic, which is the thing people get wrong.
        shape = MathTex(r"H_{\text{out}} = \left\lfloor \frac{H + 2p - k}{s} \right\rfloor + 1"
                        r"= \frac{5 + 0 - 3}{1} + 1 = 3",
                        color=BLACK, font_size=32).to_edge(DOWN, buff=0.45)
        self.play(FadeOut(mac))
        self.play(Write(shape))
        why = Text("the same 9 weights produced all 9 outputs: that reuse is the whole idea",
                   font_size=SMALL_SIZE, color=BLACK).next_to(shape, UP, buff=0.3)
        self.play(FadeIn(why))
        self.wait(1.6)
