# Start here

One page. Find your situation, read what it points at, ignore the rest. The book is
half a million words and you are never meant to read all of it.

## What is your situation?

| If this is you | Read exactly this | Time |
|---|---|---|
| **Interview in 48 hours** | The [interview card](#the-interview-card) at the top of each chapter on your loop, then your company's page in [Part XXII](part22-live-loops/index.md) or [Part XVIII](part18-company-deep-dives/index.md). Nothing else. | 2–3 h |
| **Interview in 2 weeks** | [The 8-week plan, compressed](preface/study-plan.md#the-8-week-i-have-an-interview-soon-variant), plus the round-by-round routes below. | 20–30 h |
| **Relearning after time away** | [Part I](part01-math/index.md) and [Part III](part03-neural-nets/index.md), reading only §1 "See it first" and §2 "Build the intuition" of each chapter. Skip the algebra on the first pass; it is in [Part XXIII](part23-derivations/index.md) when you want it. | a weekend |
| **Starting from scratch, months available** | The [study plan](preface/study-plan.md). | 6–9 months |
| **I need one specific thing** | The [concept index](concept-index.md): it says which page *derives* a concept and which pages only apply it. Otherwise [full contents](contents.md), or the [references](references.md) if you are chasing a source. | minutes |

## Routes by round type

Interviews are graded by round, so prepare by round.

=== "Coding round"

    1. [The coding canon](part16-coding-canon/index.md): the 60 implementations, ranked.
    2. [NumPy ↔ PyTorch cheat sheet](part16-coding-canon/01-numpy-torch-cheatsheet.md)
       and [shape drills](part16-coding-canon/02-shape-drills.md) if shapes are what
       slow you down.
    3. [Timed drills](part16-coding-canon/03-timed-drills.md) with a clock running.
    4. Write them into `practice/` with `MLBOOK_IMPL=practice pytest`, which runs your
       version against the book's tests.

    Most interviews ban AI assistance, so practise unaided and typed, not read.

=== "ML depth round"

    1. The chapters on your critical path, §3 "The idea, stated" and §5 "Systems view".
    2. §7 "Interview questions" of those chapters, which carry the follow-ups.
    3. [What staff-level signal looks like](preface/interview-signal.md#round-2-ml-depth-and-theory).

    Depth is asymmetric on purpose. The
    [level table](preface/how-to-use.md#2-asymmetric-depth-the-four-target-levels)
    says which topics you must own cold and which you only need to recognise.

=== "System design round"

    1. [The framework](part17-ml-system-design/00-framework.md). Own this one cold.
    2. The design chapter nearest the company's product, from
       [Part XVII](part17-ml-system-design/index.md).
    3. That company's page, which runs the same framework on their own business
       problem: [Part XXII](part22-live-loops/index.md) for a live loop,
       [Part XVIII](part18-company-deep-dives/index.md) otherwise.

=== "Behavioral round"

    1. [What staff-level signal looks like](preface/interview-signal.md#round-4-behavioral-and-leadership-on-ml-projects).
    2. [Your project deep dives](part20-project-deep-dive/index.md), which hold the
       narratives and the numbers.
    3. [Talking about production experience as evidence](preface/interview-signal.md#talking-about-production-experience-as-evidence).

## Routes by company

Six companies have a page keyed to the actual rounds they run, with their schedule,
what each block grades, and an ML system design walkthrough of their own problem:

[Verkada](part22-live-loops/01-verkada.md) ·
[Anduril](part22-live-loops/02-anduril.md) ·
[Uber Maps](part22-live-loops/03-uber-maps.md) ·
[Niantic Spatial](part22-live-loops/04-niantic-spatial.md) ·
[Applied Intuition](part22-live-loops/05-applied-intuition.md) ·
[GM Embodied AI](part22-live-loops/06-gm-embodied-ai.md)

Seventeen more are profiled from their public engineering writing in
[Part XVIII](part18-company-deep-dives/index.md), and two of your own projects are
written up as deep dives in [Part XX](part20-project-deep-dive/index.md) and
[Part XXI](part21-zipline-offboard/index.md).

## How to read any chapter

Every chapter has the same shape, so you can enter at the section you need.

| Section | What it is | When to read it |
|---|---|---|
| **TL;DR: the interview card** | The equations, shapes and trade-offs in 5–10 bullets | The morning of |
| **1. See it first** | An animation or figure, no algebra | First contact, or after time away |
| **2. Build the intuition** | One worked example with real numbers | Before you trust any formula |
| **3. The idea, stated** | The boxed results and their assumptions | Revision |
| **4. Implementation** | Code with a shape comment on every tensor line | Coding rounds |
| **5. Systems view** | FLOPs, memory, latency, when it breaks | Depth and design rounds |
| **6. In production** | What companies actually did, with sources | Design rounds, and for evidence |
| **7. Interview questions** | Model answers that show reasoning | The day before |
| **8. Exercises** | Graded ★ to ★★★ with solutions | Learning, not revising |

<a id="the-interview-card"></a>
The **interview card** is the first block of every chapter. Reading only the cards for
a loop is a legitimate three-hour preparation, and it is what the 48-hour row above
means.

The long derivations are not in the chapters. They are in
[Part XXIII](part23-derivations/index.md), linked from the boxed result they prove, so
a chapter stays readable and the proof stays available.

A concept is derived in exactly one chapter and then restated wherever it is used,
briefly and in context. The [concept index](concept-index.md) says which page is which,
so you never re-read a three-line restatement hoping it was the full treatment.

## Running the code

```bash
pip install -r requirements.txt && pip install -e .
pytest -q                    # every implementation is tested against a reference
make visuals                 # render the animations (needs manim, ffmpeg, LaTeX)
mkdocs serve                 # browse locally at http://127.0.0.1:8000
```

Implementations live in `src/mlbook/`, their tests in `tests/`, and the stubs you
retype from memory in `practice/`. See
[the coding canon](part16-coding-canon/index.md) for how the sandbox works.
