"""A matrix is a transformation of space, and eigenvectors are what it leaves alone.

The point of this one is to stop a matrix from looking like a box of numbers. The
grid bends, the unit square becomes a parallelogram whose area is the determinant,
and two directions refuse to rotate.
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
    Create,
    FadeIn,
    FadeOut,
    MathTex,
    NumberPlane,
    Polygon,
    Text,
    VGroup,
    Write,
)

from _style import LABEL_SIZE, SMALL_SIZE, TAB_BLUE, TAB_GREEN, TAB_ORANGE, TAB_RED, TITLE_SIZE, BookScene

ANIMATIONS = {
    "MatrixAsTransformation": {
        "slug": "part01_linear_map",
        "beats": [6.0, 10.0, 13.8, 18.0, 22.0, 26.5],
        "cols": 3,
        "caption": "A 2x2 matrix bends the whole grid. The unit square's new area is "
                   "the determinant, and the two directions that do not rotate are the "
                   "eigenvectors.",
    },
}

A = np.array([[2.0, 1.0], [0.5, 1.5]])


def _m3(M: np.ndarray) -> np.ndarray:
    """Manim applies 3x3 matrices to points, so embed the 2x2."""
    out = np.eye(3)
    out[:2, :2] = M
    return out


class MatrixAsTransformation(BookScene):
    def construct(self) -> None:
        title = Text("A matrix is a transformation of space", font_size=TITLE_SIZE, color=BLACK)
        title.to_edge(UP, buff=0.3)
        mat = MathTex(r"A = \begin{bmatrix} 2 & 1 \\ 0.5 & 1.5 \end{bmatrix}",
                      color=BLACK, font_size=36).next_to(title, DOWN, buff=0.2)
        self.play(Write(title))
        self.play(Write(mat))

        plane = NumberPlane(
            x_range=[-6, 6, 1], y_range=[-3.4, 3.4, 1], x_length=11, y_length=6.2,
            background_line_style={"stroke_color": "#b9c6d2", "stroke_width": 1.4, "stroke_opacity": 0.9},
            axis_config={"stroke_color": BLACK, "stroke_width": 2},
        ).shift(DOWN * 0.6)
        self.play(Create(plane), run_time=1.2)

        # Beat 1: the two basis vectors and the unit square they span.
        def arrow(vec, color):
            return Arrow(plane.c2p(0, 0), plane.c2p(*vec), buff=0, color=color,
                         stroke_width=6, max_tip_length_to_length_ratio=0.22)

        e1, e2 = arrow([1, 0], TAB_RED), arrow([0, 1], TAB_GREEN)
        square = Polygon(plane.c2p(0, 0), plane.c2p(1, 0), plane.c2p(1, 1), plane.c2p(0, 1),
                         color=TAB_BLUE, fill_opacity=0.25, stroke_width=3)
        lab = Text("the unit square, area 1", font_size=SMALL_SIZE, color=BLACK)
        lab.next_to(square, UP + RIGHT, buff=0.1)
        self.play(FadeIn(square), Create(e1), Create(e2), FadeIn(lab))
        self.wait(0.8)

        # Beat 2: every column of A is where a basis vector lands.
        cols = MathTex(r"A e_1 = \begin{bmatrix} 2 \\ 0.5 \end{bmatrix}, \quad "
                       r"A e_2 = \begin{bmatrix} 1 \\ 1.5 \end{bmatrix}",
                       color=BLACK, font_size=32).to_corner(LEFT + DOWN, buff=0.45)
        self.play(Write(cols))
        self.wait(0.6)

        # Beat 3: apply it, and watch the grid itself bend.
        M = _m3(A)
        self.play(FadeOut(lab),
                  plane.animate.apply_matrix(M),
                  square.animate.apply_matrix(M, about_point=plane.c2p(0, 0)),
                  e1.animate.apply_matrix(M, about_point=plane.c2p(0, 0)),
                  e2.animate.apply_matrix(M, about_point=plane.c2p(0, 0)),
                  run_time=2.6)
        det = np.linalg.det(A)
        area = MathTex(rf"\det A = {det:.2f} = \text{{new area}}", color=BLACK, font_size=34)
        area.to_corner(RIGHT + DOWN, buff=0.45)
        self.play(Write(area))
        self.wait(1.0)

        # Beat 4: undo the warp. The eigen demonstration needs a fixed grid,
        # because "this vector did not rotate" is only visible against axes that
        # did not move either.
        self.play(FadeOut(square, e1, e2, cols, area),
                  plane.animate.apply_matrix(_m3(np.linalg.inv(A))), run_time=1.6)

        vals, vecs = np.linalg.eig(A)
        vals = vals.real
        vecs = vecs.real
        order = np.argsort(-vals)
        vals, vecs = vals[order], vecs[:, order]
        v1 = vecs[:, 0] / np.linalg.norm(vecs[:, 0])

        # A generic vector: A turns it.
        u = np.array([-0.6, 1.9])
        Au = A @ u
        u_arrow = arrow(u, TAB_GREEN)
        u_lab = MathTex("u", color=TAB_GREEN, font_size=32).next_to(plane.c2p(*u), LEFT, buff=0.12)
        self.play(Create(u_arrow), FadeIn(u_lab))
        Au_arrow = arrow(Au, TAB_GREEN)
        Au_lab = MathTex("Au", color=TAB_GREEN, font_size=32).next_to(plane.c2p(*Au), RIGHT, buff=0.12)
        turned = Text("a generic vector turns", font_size=SMALL_SIZE, color=TAB_GREEN)
        turned.to_corner(LEFT + DOWN, buff=0.4)
        self.play(Create(Au_arrow), FadeIn(Au_lab), FadeIn(turned))
        self.wait(1.2)

        # Beat 5: an eigenvector does not turn, it only stretches.
        self.play(FadeOut(u_arrow, u_lab, Au_arrow, Au_lab, turned))
        span = Arrow(plane.c2p(*(-v1 * 3.0)), plane.c2p(*(v1 * 3.0)), buff=0,
                     color=TAB_ORANGE, stroke_width=2, max_tip_length_to_length_ratio=0.0)
        v_arrow = arrow(v1 * 1.3, TAB_ORANGE)
        v_lab = MathTex("v", color=TAB_ORANGE, font_size=32).next_to(plane.c2p(*(v1 * 1.3)), UP, buff=0.12)
        self.play(Create(span), Create(v_arrow), FadeIn(v_lab))
        Av = A @ (v1 * 1.3)
        Av_arrow = arrow(Av, TAB_ORANGE)
        Av_lab = MathTex(r"Av = \lambda v", color=TAB_ORANGE, font_size=32)
        Av_lab.next_to(plane.c2p(*Av), UP + RIGHT, buff=0.12)
        stay = Text("an eigenvector only stretches, it stays on its own line",
                    font_size=SMALL_SIZE, color=TAB_ORANGE).to_corner(LEFT + DOWN, buff=0.4)
        self.play(Create(Av_arrow), FadeIn(Av_lab), FadeIn(stay))
        self.wait(1.4)

        # Beat 6: the second eigenvector, and the numbers.
        v2 = vecs[:, 1] / np.linalg.norm(vecs[:, 1])
        span2 = Arrow(plane.c2p(*(-v2 * 2.6)), plane.c2p(*(v2 * 2.6)), buff=0,
                      color=TAB_BLUE, stroke_width=2, max_tip_length_to_length_ratio=0.0)
        v2_arrow = arrow(v2 * 1.3, TAB_BLUE)
        eq = MathTex(rf"\lambda_1 = {vals[0]:.2f}, \qquad \lambda_2 = {vals[1]:.2f}",
                     color=BLACK, font_size=34).to_corner(RIGHT + DOWN, buff=0.4)
        why = Text("lambda > 1 stretches, lambda < 1 shrinks, and det A is their product",
                   font_size=SMALL_SIZE, color=BLACK)
        why.next_to(stay, UP, buff=0.14).align_to(stay, LEFT)
        self.play(Create(span2), Create(v2_arrow), Write(eq), FadeIn(why))
        self.wait(1.6)
