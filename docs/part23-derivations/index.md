# Part XXIII: Derivations

> **Why this part exists.** A chapter that opens with three pages of algebra is unread
> at 7am on the day of an interview, and a book that drops the algebra is not worth
> keeping afterwards. So the algebra moved here. Each chapter keeps the picture, the
> worked example, and the boxed result it wants you to reproduce at a whiteboard; the
> full derivation lives in this part, one link away, with nothing skipped.

## How to use it

Read a chapter first. When a boxed result makes you ask "why is that true", follow its
**Derivation** link, which lands on the proof with its assumptions stated. Each entry
here is self-contained: it restates the setup, derives the result without gaps, and
ends with the one sentence about what the result means that the chapter also carries.

You can also read this part straight through as a refresher, which is a different and
useful exercise: it is the book's mathematics with the engineering removed.

## What belongs here

A derivation moves here when it is longer than about fifteen lines, or when it is
machinery you would not reproduce in an interview. What stays in the chapter:

* the statement of the result, boxed;
* the assumptions it needs;
* one sentence on what it means and what breaks when the assumption fails;
* a worked numeric instance, because an instance is worth more than a proof when you
  are trying to remember something under pressure.

## Index

| Derivation | Used by | Entry |
|---|---|---|
| Softmax Jacobian and the cross-entropy gradient | [Information theory](../part01-math/05-information-theory.md), [Neural nets](../part03-neural-nets/index.md) | [Mathematics](01-math.md#d-softmax-gradient) |
| Gradient descent convergence on a quadratic | [Optimization](../part01-math/06-optimization.md) | [Mathematics](01-math.md#d-gd-convergence) |
| Adam's bias correction | [Optimization](../part01-math/06-optimization.md) | [Mathematics](01-math.md#d-adam-bias) |
| Why AdamW is not Adam plus L2 | [Optimization](../part01-math/06-optimization.md) | [Mathematics](01-math.md#d-adamw) |
| The SVD, and what the singular values mean | [Linear algebra](../part01-math/01-linear-algebra.md) | [Mathematics](01-math.md#d-svd) |
| Eigendecomposition and the spectral theorem | [Linear algebra](../part01-math/01-linear-algebra.md) | [Mathematics](01-math.md#d-eigen) |

This index grows as chapters migrate to the visual-first contract in `STYLE.md`. A
chapter that has not migrated yet still carries its derivations inline, which is why
the table is shorter than the book.
