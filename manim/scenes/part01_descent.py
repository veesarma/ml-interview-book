"""Gradient descent: why the gradient points uphill and what the step size costs.

Built for someone who has not thought about this in a while. The first beat is a
bowl and a ball, the last beat is the update rule, and the middle beats are the
reason the rule looks like that.
"""

from __future__ import annotations

import numpy as np
from manim import (
    BLACK,
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Arrow,
    Axes,
    Create,
    Dot,
    FadeIn,
    FadeOut,
    MathTex,
    Text,
    Transform,
    VGroup,
    Write,
)

from _style import (
    LABEL_SIZE,
    SMALL_SIZE,
    TAB_BLUE,
    TAB_GREEN,
    TAB_ORANGE,
    TAB_RED,
    TITLE_SIZE,
    BookScene,
)

ANIMATIONS = {
    "GradientDescentBowl": {
        "slug": "part01_descent",
        "beats": [5.2, 8.5, 11.5, 17.5, 23.5, 26.8],
        "cols": 3,
        "caption": "Gradient descent on f(w) = w squared: the slope, the step, "
                   "and what happens when the step is too large.",
    },
}

F = lambda w: 0.5 * w**2          # noqa: E731  a bowl, so the slope is just w
DF = lambda w: w                  # noqa: E731


class GradientDescentBowl(BookScene):
    def construct(self) -> None:
        title = Text("Gradient descent", font_size=TITLE_SIZE, color=BLACK).to_edge(UP, buff=0.35)
        self.play(Write(title))

        ax = Axes(
            x_range=[-3.2, 3.2, 1], y_range=[0, 5, 1], x_length=8.2, y_length=4.2,
            axis_config={"color": BLACK, "stroke_width": 2, "include_ticks": True},
            tips=False,
        ).shift(DOWN * 0.45)
        xlab = MathTex("w", color=BLACK, font_size=36).next_to(ax.x_axis, RIGHT, buff=0.2)
        ylab = MathTex("f(w)", color=BLACK, font_size=36).next_to(ax.y_axis, UP, buff=0.2)
        curve = ax.plot(F, x_range=[-3.1, 3.1], color=TAB_BLUE, stroke_width=5)
        self.play(Create(ax), FadeIn(xlab, ylab))
        self.play(Create(curve))

        # Beat 1: we are standing somewhere and we cannot see the whole bowl.
        w0 = 2.6
        ball = Dot(ax.c2p(w0, F(w0)), color=TAB_RED, radius=0.11)
        here = Text("you are here", font_size=SMALL_SIZE, color=BLACK).next_to(ball, UP, buff=0.25)
        self.play(FadeIn(ball), FadeIn(here))
        self.wait(0.6)

        # Beat 2: the slope is the only thing you can measure locally.
        self.play(FadeOut(here))
        slope = DF(w0)
        tangent = ax.plot(
            lambda x: F(w0) + slope * (x - w0), x_range=[w0 - 1.5, w0 + 0.7],
            color=TAB_ORANGE, stroke_width=5,
        )
        slope_txt = MathTex(
            r"f'(w) = w \;\Rightarrow\; f'(2.6) = 2.6", color=BLACK, font_size=34
        ).to_corner(LEFT + UP, buff=0.9).shift(DOWN * 0.7)
        self.play(Create(tangent), Write(slope_txt))
        self.wait(0.8)

        # Beat 3: the gradient points uphill, so you go the other way.
        up_arrow = Arrow(
            ax.c2p(w0, F(w0)), ax.c2p(w0 + 0.9, F(w0) + 0.9 * slope),
            color=TAB_ORANGE, buff=0, stroke_width=6,
        )
        up_lab = Text("gradient: uphill", font_size=SMALL_SIZE, color=TAB_ORANGE).next_to(up_arrow, RIGHT, buff=0.15)
        down_arrow = Arrow(
            ax.c2p(w0, F(w0)), ax.c2p(w0 - 0.9, F(w0) - 0.9 * slope),
            color=TAB_GREEN, buff=0, stroke_width=6,
        )
        down_lab = Text("so step this way", font_size=SMALL_SIZE, color=TAB_GREEN).next_to(down_arrow, UP, buff=0.2)
        self.play(FadeIn(up_arrow), FadeIn(up_lab))
        self.play(FadeIn(down_arrow), FadeIn(down_lab))
        self.wait(0.8)

        # Beat 4: the update rule, and a few steps of it actually running.
        rule = MathTex(r"w \leftarrow w - \eta\, f'(w)", color=BLACK, font_size=40)
        rule.next_to(title, DOWN, buff=0.25)
        self.play(Transform(slope_txt, rule))
        self.play(FadeOut(up_arrow, up_lab, down_arrow, down_lab, tangent))

        eta = 0.45
        w = w0
        trail = VGroup()
        for _ in range(6):
            w_next = w - eta * DF(w)
            step = Arrow(ax.c2p(w, F(w)), ax.c2p(w_next, F(w_next)),
                         color=TAB_GREEN, buff=0, stroke_width=5, max_tip_length_to_length_ratio=0.25)
            trail.add(step)
            self.play(FadeIn(step), ball.animate.move_to(ax.c2p(w_next, F(w_next))), run_time=0.45)
            w = w_next
        eta_lab = Text(f"eta = {eta}: steady progress", font_size=SMALL_SIZE, color=TAB_GREEN).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(eta_lab))
        self.wait(1.0)

        # Beat 5: too large a step and the same rule diverges.
        self.play(FadeOut(trail), FadeOut(eta_lab))
        w = 1.2
        ball2 = Dot(ax.c2p(w, F(w)), color=TAB_RED, radius=0.11)
        self.play(Transform(ball, ball2))
        big = 2.4
        osc = VGroup()
        for _ in range(4):
            w_next = w - big * DF(w)
            w_next = float(np.clip(w_next, -3.0, 3.0))
            step = Arrow(ax.c2p(w, F(w)), ax.c2p(w_next, F(w_next)),
                         color=TAB_RED, buff=0, stroke_width=5, max_tip_length_to_length_ratio=0.2)
            osc.add(step)
            self.play(FadeIn(step), ball.animate.move_to(ax.c2p(w_next, F(w_next))), run_time=0.45)
            w = w_next
        big_lab = Text(f"eta = {big}: overshoots and grows", font_size=SMALL_SIZE, color=TAB_RED).to_edge(DOWN, buff=0.3)
        self.play(FadeIn(big_lab))
        self.wait(1.0)

        # Beat 6: the condition that separates the two, stated once.
        cond = MathTex(r"\text{converges iff } 0 < \eta < \tfrac{2}{L}, \quad L = f''(w) = 1",
                       color=BLACK, font_size=34).to_edge(DOWN, buff=0.3)
        self.play(Transform(big_lab, cond))
        self.wait(1.4)
