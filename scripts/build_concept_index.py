#!/usr/bin/env python3
"""Generate docs/concept-index.md: for each core concept, where it is derived,
where it is drilled, and where it is applied.

The book teaches a concept once and then restates it wherever it is used, which
is right for a reference but leaves a reader unable to tell which rung of the
ladder they have landed on. This index makes the ladder explicit:

    DERIVED   the one chapter that builds it from first principles
    DRILLED   the coding canon and the breadth review, for recall under time
    APPLIED   design, company and project chapters that use it in anger

Curate CONCEPTS below; the locations are found by scanning, so they cannot drift
from the book. Run with `make concept-index`.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
OUT = DOCS / "concept-index.md"

# name -> (heading pattern, body pattern, home page relative to docs/)
# Two patterns, because a heading says "Calibration" while the body is what proves
# the page actually covers it rather than name-dropping it.
CONCEPTS: dict[str, tuple[str, str, str]] = {
    "Attention (scaled dot-product)": (
        r"attention",
        r"scaled[- ]dot[- ]product|QK\^?\\?top|\\sqrt\{d_k\}",
        "part05-sequence-transformers/03-attention-mathematics.md"),
    "Backpropagation and the chain rule": (
        r"backprop|chain rule|gradient flow",
        r"backpropagat|chain rule",
        "part03-neural-nets/02-backpropagation.md"),
    "Cross-entropy and the softmax gradient": (
        r"cross[- ]entropy|softmax",
        r"cross[- ]entropy",
        "part01-math/05-information-theory.md"),
    "KL divergence": (
        r"kl diverg|kullback|divergence",
        r"KL divergence|D_\{\\mathrm\{KL|\\KL",
        "part01-math/05-information-theory.md"),
    "Calibration and ECE": (
        r"calibrat",
        r"expected calibration error|reliability diagram|temperature scaling|\bECE\b",
        "part13-retrieval-eval-reliability/03-uncertainty-reliability.md"),
    "KV cache": (
        r"kv[- ]cache|cache",
        r"kv[- ]cache",
        "part06-llm-training/04-efficient-attention-kv-cache.md"),
    "LoRA and low-rank adaptation": (
        r"lora|low[- ]rank",
        r"\blora\b|low[- ]rank adapt",
        "part06-llm-training/06-fine-tuning-lora.md"),
    "Normalization (LayerNorm, RMSNorm)": (
        r"norm",
        r"layer ?norm|rmsnorm",
        "part03-neural-nets/05-normalization.md"),
    "Positional encodings and RoPE": (
        r"position|rope|rotary",
        r"\brope\b|rotary|positional encoding",
        "part05-sequence-transformers/05-positional-encodings.md"),
    "IoU and non-maximum suppression": (
        r"\biou\b|non[- ]max|nms|detection metric",
        r"non[- ]max|\biou\b|intersection over union",
        "part04-vision/04-detection.md"),
    "Bird's-eye-view lifting": (
        r"bev|bird'?s[- ]eye|lift",
        r"bird'?s[- ]eye|\bbev\b",
        "part11-perception-autonomy/02-multi-camera-bev.md"),
    "Approximate nearest neighbours": (
        r"nearest neighbou?r|ann\b|hnsw|index|retriev",
        r"hnsw|approximate nearest neighbou?r|\bivf\b",
        "part13-retrieval-eval-reliability/01-retrieval-and-rag.md"),
    "Contrastive learning and InfoNCE": (
        r"contrastive|infonce|clip",
        r"infonce|contrastive (loss|objective)",
        "part08-multimodal/03-clip-contrastive.md"),
    "The Kalman filter": (
        r"kalman|filter|track",
        r"kalman",
        "part11-perception-autonomy/04-tracking.md"),
    "PPO and the clipped objective": (
        r"ppo|policy gradient|clipped",
        r"clipped surrogate|\bppo\b",
        "part12-rl/04-policy-gradients-ppo.md"),
    "Diffusion forward and reverse process": (
        r"diffusion|denois|noise schedule",
        r"noise schedule|reverse process|denoising diffusion",
        "part09-generative/03-diffusion.md"),
    "Quantization": (
        r"quantiz|int8|int4|precision",
        r"quantiz|\bint8\b|\bint4\b|\bfp8\b",
        "part06-llm-training/05-quantization.md"),
    "Bias and variance": (
        r"bias[ -]variance|overfit|generali",
        r"bias[ -]variance",
        "part02-classical/01-linear-regression.md"),
}

DRILL_PARTS = ("part16-coding-canon", "part19-breadth-review")
# Pages that are indexes, plans or appendices rather than places a concept lives.
SKIP = ("contents.md", "concept-index.md", "start-here.md", "references.md",
        "index.md", "preface/")


def label(rel: str) -> str:
    """A short human label for a page, e.g. 'XVII.3 Ads CTR'."""
    part, _, name = rel.partition("/")
    name = re.sub(r"^\d+-", "", name).removesuffix(".md").replace("-", " ")
    return f"{part.split('-', 1)[0].removeprefix('part')}. {name}"


def main() -> int:
    pages = []
    for p in sorted(DOCS.rglob("*.md")):
        rel = str(p.relative_to(DOCS))
        if any(s in rel for s in SKIP):
            continue
        pages.append((rel, p.read_text(encoding="utf-8")))

    rows = []
    for name, (head_pat, body_pat, home) in CONCEPTS.items():
        head_rx, body_rx = re.compile(head_pat, re.I), re.compile(body_pat, re.I)
        drilled, applied = [], []
        for rel, text in pages:
            if rel == home:
                continue
            heads = re.findall(r"^#{2,4} (.+)$", text, re.M)
            # a heading about it, and a body that actually covers it
            if not any(head_rx.search(h) for h in heads):
                continue
            if len(body_rx.findall(text)) < 2:
                continue
            (drilled if rel.startswith(DRILL_PARTS) else applied).append(rel)
        if not (DOCS / home).is_file():
            print(f"  ! home page missing for {name}: {home}", file=sys.stderr)
        rows.append((name, home, drilled, applied))

    def links(rels: list[str], depth_prefix: str = "") -> str:
        if not rels:
            return "none"
        return " · ".join(f"[{label(r)}]({depth_prefix}{r})" for r in rels)

    out = ["""# Concept index

The book teaches each idea once and then uses it wherever it is needed. That is right
for a reference and confusing on arrival, because landing on *calibration* in a design
chapter tells you nothing about whether you have found the full treatment or a
three-line restatement.

This index says which it is. Every concept has exactly one page where it is **derived**;
everywhere else it is either **drilled** for recall or **applied** to a problem.

* **Derived** is where to go to actually learn it. Start here if it is new or rusty.
* **Drilled** is the coding canon and the breadth review: recall under time pressure,
  not explanation.
* **Applied** is a design, company or project chapter using it in anger. These restate
  only the part they need, and they add the context that makes it matter.

A concept is listed under a page only when that page gives it a heading of its own, so
passing mentions are not counted.

| Concept | Derived | Drilled | Applied |
|---|---|---|---|"""]
    for name, home, drilled, applied in rows:
        out.append(f"| **{name}** | [{label(home)}]({home}) | {links(drilled)} | {links(applied)} |")

    out.append("""
## Using this with the rest of the book

If a concept is new, read its **derived** page, which now opens with a picture and a
worked example before any algebra, and follow the link to
[Part XXIII](part23-derivations/index.md) when you want the proof.

If it is rusty, read the **derived** page's interview card and then one **applied**
row, which is usually faster than re-reading the derivation.

If you are a week out from a loop, work the **drilled** entries with a timer and use
the derived pages only to repair what you get wrong.

*Generated by `scripts/build_concept_index.py`. Edit the concept list there, not here.*""")

    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} with {len(rows)} concepts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
