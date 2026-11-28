# Part XXII: Live interview loops

> **Why this matters at staff level.** Part XVIII profiles sixteen companies from their
> public engineering writing. This part is narrower and more useful: six companies with
> a live loop, each page keyed to the actual round structure the recruiter sent, so you
> prepare for the interview you are going to sit, in the shape it will arrive in.
> The technical depth follows the same contract as Part XVIII, and every rationale
> still carries a public source.

## How this part differs from Part XVIII

Each page adds a section Part XVIII does not have: **your loop, round by round**. It
lists the blocks in the order they happen, what each block is graded on, and which
chapter to re-read the night before. The rest of the page follows the Part XVIII
contract: the business, the ML problems, the publicly described stack, deep dives on
the paradigms the company owns, likely questions phrased as their business problem,
and verified sources.

Three rules carry over, and they matter more here because you are about to be in the
room with the people who built these systems:

* **Never attribute a design choice without a public source.** These interviewers know
  exactly what is public.
* **Mark inference as inference.** "The AF64 post implies" is a strong sentence. "They
  use X" when you cannot cite X is a red flag.
* **Say what you would measure.** A decision without an evaluation plan reads as taste,
  not engineering.

Where a company publishes little, the page says so and leaves the gap visible. Thin
public record is itself interview-relevant: it tells you the loop will lean on your
reasoning from first principles instead of on their papers.

## The six loops

| Company | Role | Round format in hand | Page |
|---|---|---|---|
| Verkada | Computer vision, cameras and Command | Full onsite schedule with named blocks | [Verkada](01-verkada.md) |
| Anduril | Drone perception and autonomy | Full onsite schedule plus a HackerRank round | [Anduril](02-anduril.md) |
| Uber | Sr MLE, Maps Optimization | Coding plus design and architecture round | [Uber Maps Optimization](03-uber-maps.md) |
| Niantic Spatial | Senior computer vision engineer | 3D CV depth round with a shared-IDE coding problem | [Niantic Spatial](04-niantic-spatial.md) |
| Applied Intuition | Perception | Initial technical round | [Applied Intuition](05-applied-intuition.md) |
| General Motors | Sr MLE, Embodied AI | Technical and functional screen | [GM Embodied AI](06-gm-embodied-ai.md) |

## What the six loops have in common

Five of the six are perception companies that put a model where the compute is scarce:
on a camera, on an aircraft, on a phone, on a vehicle. The sixth, Uber Maps
Optimization, replaces the compute constraint with a graph constraint: roughly a
hundred million road segments that have to be scored continuously. Both shapes reward
the same instinct, which is the instinct to prepare:

> Given a hard budget (watts, grams, milliseconds, queries per second), which stage of
> the pipeline do you move, which approximation do you accept, and what do you measure
> to prove the approximation was safe?

That question is the spine of every page in this part. The companies differ in the
budget and in what "safe" means.

## Preparation order

Prepare by date, not by interest. Each page opens with its loop, so the first ten
minutes of reading tells you what you are optimising for. Then:

1. **The coding blocks first.** They are the most mechanical and the most recoverable
   with practice. Part XVI's [coding canon](../part16-coding-canon/index.md) and the
   [timed drills](../part16-coding-canon/03-timed-drills.md) are the material.
2. **The depth round second.** This is the one where your own projects carry you.
   Part XX's [project deep dive](../part20-project-deep-dive/index.md) holds the
   narratives; this part tells you which parts of them the company cares about.
3. **The design round third**, with [the framework](../part17-ml-system-design/00-framework.md)
   and the one design chapter closest to the company's product.
4. **The behavioural block last**, because it is the one where fresh preparation helps
   least and a rested voice helps most.

!!! warning "No AI assistance in these processes"
    Verkada, Uber and Niantic Spatial all state in writing that outside AI tools are
    not permitted at any stage of their interviews. Practise the way you will be
    graded: write the coding-canon implementations by hand, with no completion, with a
    timer running. The [practice sandbox](../part16-coding-canon/index.md) exists for
    exactly this.
