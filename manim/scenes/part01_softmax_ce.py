"""Softmax and cross-entropy, ending at the gradient that makes the pair famous.

Three scores go in, three probabilities come out, one of them is the right answer,
and the gradient turns out to be the difference between what you said and what was
true. That last fact is the reason this loss is everywhere.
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
    Rectangle,
    Text,
    Transform,
    VGroup,
    Write,
)

from _style import LABEL_SIZE, SMALL_SIZE, TAB_BLUE, TAB_GREEN, TAB_ORANGE, TAB_RED, TITLE_SIZE, BookScene

ANIMATIONS = {
    "SoftmaxCrossEntropy": {
        "slug": "part01_softmax_ce",
        "beats": "auto",
        "cols": 3,
        "caption": "Logits become probabilities, the loss reads off the true class, "
                   "and the gradient is just p minus y.",
    },
}

LOGITS = np.array([2.0, 1.0, -0.5])
CLASSES = ["cat", "dog", "bird"]
TRUE = 1  # the answer is dog, which the model currently gets wrong


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


class SoftmaxCrossEntropy(BookScene):
    def bars(self, vals, colors, labels, origin, height=2.4, width=0.75, gap=0.42, fmt="{:.2f}"):
        """A little bar chart, built by hand so the numbers sit on the bars."""
        group = VGroup()
        scale = height / max(abs(v) for v in vals) if max(abs(v) for v in vals) else 1
        for i, (v, c, lab) in enumerate(zip(vals, colors, labels)):
            h = abs(v) * scale
            bar = Rectangle(width=width, height=max(h, 0.02), fill_color=c,
                            fill_opacity=0.85, stroke_color=c, stroke_width=2)
            x = origin[0] + i * (width + gap)
            bar.move_to([x, origin[1] + (h / 2 if v >= 0 else -h / 2), 0])
            num = MathTex(fmt.format(v), color=BLACK, font_size=28)
            num.next_to(bar, UP if v >= 0 else DOWN, buff=0.12)
            name = Text(lab, font_size=SMALL_SIZE, color=BLACK)
            name.next_to([x, origin[1], 0], DOWN, buff=0.42)
            group.add(VGroup(bar, num, name))
        return group

    def construct(self) -> None:
        title = Text("Softmax and cross-entropy", font_size=TITLE_SIZE, color=BLACK).to_edge(UP, buff=0.3)
        self.play(Write(title))

        colors = [TAB_BLUE, TAB_GREEN, TAB_ORANGE]
        base = [-4.6, -1.6, 0]

        # Beat 1: raw scores. They are not probabilities and one is negative.
        lab_z = MathTex(r"z \in \mathbb{R}^3 \quad \text{(logits: any real number)}",
                        color=BLACK, font_size=32).next_to(title, DOWN, buff=0.3)
        bars_z = self.bars(LOGITS, colors, CLASSES, base)
        p_cap = Text("what the model says", font_size=SMALL_SIZE, color=BLACK)
        p_cap.next_to(bars_z, DOWN, buff=0.78)
        self.play(Write(lab_z))
        self.play(Create(bars_z), FadeIn(p_cap))
        self.wait(0.8)
        self.mark("raw logits: any real number, one of them negative")

        # Beat 2: exponentiate. Everything becomes positive, gaps get bigger.
        e = np.exp(LOGITS - LOGITS.max())
        lab_e = MathTex(r"e^{z_i} \quad \text{(positive, and gaps widen)}",
                        color=BLACK, font_size=32).move_to(lab_z)
        bars_e = self.bars(e, colors, CLASSES, base)
        self.play(Transform(lab_z, lab_e), Transform(bars_z, bars_e), run_time=1.1)
        self.wait(0.8)
        self.mark("exponentiate: everything positive, gaps widened")

        # Beat 3: divide by the sum. Now it is a distribution.
        p = softmax(LOGITS)
        lab_p = MathTex(r"p_i = \frac{e^{z_i}}{\sum_j e^{z_j}} \quad \Rightarrow \quad \sum_i p_i = 1",
                        color=BLACK, font_size=32).move_to(lab_z)
        bars_p = self.bars(p, colors, CLASSES, base)
        self.play(Transform(lab_z, lab_p), Transform(bars_z, bars_p), run_time=1.1)
        self.wait(0.8)
        self.mark("divide by the sum: now it is a distribution")

        # Beat 4: the label, and the loss that reads one number off the bars.
        y = np.zeros(3)
        y[TRUE] = 1.0
        y_bars = self.bars(y, [TAB_RED if i == TRUE else "#cccccc" for i in range(3)],
                           CLASSES, [1.6, -1.6, 0], fmt="{:.0f}")
        y_cap = Text("the label y, one-hot", font_size=SMALL_SIZE, color=BLACK)
        y_cap.next_to(y_bars, DOWN, buff=0.55)
        self.play(Create(y_bars), FadeIn(y_cap))
        loss = -np.log(p[TRUE])
        lab_L = MathTex(rf"L = -\log p_{{\text{{dog}}}} = -\log {p[TRUE]:.2f} = {loss:.2f}",
                        color=BLACK, font_size=34).move_to(lab_z)
        self.play(Transform(lab_z, lab_L))
        self.wait(0.8)
        self.mark("the label, and the loss reading one bar")

        # Beat 5: why -log. Confident and wrong is punished without bound.
        note = Text("-log p is 0 when you are certain and right, and grows without bound "
                    "as you get confidently wrong", font_size=SMALL_SIZE, color=BLACK)
        note.to_edge(DOWN, buff=0.35)
        self.play(FadeOut(p_cap), FadeIn(note))
        self.wait(0.8)
        self.mark("why -log: confidently wrong is punished without bound")

        # Beat 6: the gradient. This is the line worth memorising.
        self.play(FadeOut(note), FadeOut(y_bars), FadeOut(y_cap))
        g = p - y
        grad_bars = self.bars(g, [TAB_BLUE, TAB_RED, TAB_ORANGE], CLASSES, [1.6, -1.6, 0])
        grad_lab = MathTex(r"\frac{\partial L}{\partial z} = p - y",
                           color=BLACK, font_size=42).move_to(lab_z)
        g_cap = Text("the gradient", font_size=SMALL_SIZE, color=BLACK)
        g_cap.next_to(grad_bars, DOWN, buff=0.75)
        read = Text("push the wrong classes down, push the true class up, "
                    "by exactly how wrong you were", font_size=SMALL_SIZE, color=BLACK)
        read.to_edge(DOWN, buff=0.18)
        self.play(Create(grad_bars), FadeIn(g_cap), Transform(lab_z, grad_lab))
        self.play(FadeIn(read))
        self.wait(0.8)
        self.mark("the gradient is p minus y")
