# Manim scenes

Animated figures built with Manim Community. One scene produces three things, so
nothing is authored twice and the video and the still cannot drift:

| Output | Path | Used by |
|---|---|---|
| Clip | `docs/assets/anim/<slug>.mp4` | the website and the hosted reader |
| Storyboard | `docs/assets/figures/<slug>.png` | the EPUB, the PDF, and copying into notes |
| Include | `snippets/anim/<slug>.md` | the one line a chapter writes |

## Writing a scene

Inherit from `BookScene` in `_style.py`, which sets the white background and the
tab10 palette the book's matplotlib figures already use. LaTeX is installed, so
`MathTex` works; prefer it over unicode in `Text`.

Declare what to render at module level:

```python
ANIMATIONS = {
    "GradientDescentBowl": {
        "slug": "part01_descent",
        "beats": [5.2, 8.5, 11.5, 17.5, 23.5, 26.8],
        "cols": 3,
        "caption": "One sentence. It becomes the figure caption and the alt text.",
    },
}
```

`beats` are the timestamps the storyboard samples. Pick them so every panel shows
a finished state; a beat during a transition gives you a half-drawn panel.

## Building

```sh
make visuals                                  # everything stale
python3 scripts/build_visuals.py part01       # one part
python3 scripts/build_visuals.py --beats-only # retune beats, no re-render
python3 scripts/build_visuals.py --list       # what is declared
```

Rendering needs manim, ffmpeg and LaTeX. `--beats-only` needs only ffmpeg and
Pillow, and it is what you want while choosing timestamps, since a re-render
costs minutes and a storyboard rebuild costs seconds.

## Using one in a chapter

```markdown
--8<-- "snippets/anim/part01_descent.md"
```

That expands to a `<video>` with the storyboard as its poster on the web, and is
swapped for the storyboard image when the EPUB and PDF are built.
