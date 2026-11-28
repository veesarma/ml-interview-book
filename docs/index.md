# The ML Interview Book

**From first principles to the frontier, for staff-level ML interviews.**

**[Start here](start-here.md)**: find your situation, get the pages that match it.
**[Full contents](contents.md)**: every part and chapter on one page.

This book is organised as a compendium rather than a syllabus. Every chapter connects one topic downward to
its mathematics and upward to the modern foundation-model stack, until you can move
freely between

$$
\text{equation} \rightarrow \text{implementation} \rightarrow \text{architecture} \rightarrow \text{training dynamics} \rightarrow \text{distributed system} \rightarrow \text{evaluation} \rightarrow \text{production case study.}
$$

Three standards are applied to every topic:

| Standard | The bar |
|---|---|
| **Math** | Derive and explain the important equations without hand-waving. |
| **Code** | Implement the core algorithm without calling a library implementation, with every tensor shape written down. |
| **Systems** | Explain when it works, when it fails, its compute and memory characteristics, and how a real company trained, deployed, and evaluated it. |

## How the book is organised

```mermaid
flowchart TB
  A[I-III. Math, classical ML, neural nets] --> B[IV-XI. The five pillars:<br/>vision, Transformers, LLM training,<br/>post-training, perception]
  B --> C[XII-XV. RL, retrieval and evaluation,<br/>systems, interpretability]
  C --> D[XVI. Coding canon]
  C --> E[XVII. ML system design]
  D --> F[XVIII, XXII. Companies]
  E --> F
  F --> G[XX, XXI. Your own projects]
  H[XXIII. Derivations appendix] -.- A
  H -.- B
```

Parts I to III are the substrate. Parts IV to XI are the pillars for a perception,
multimodal and LLM engineer. Parts XII to XV are what separates senior from staff.
Part XVI is the coding canon, Part XVII is system design, Parts XVIII and XXII are
companies, Parts XX and XXI are your own work, and Part XXIII holds the derivations
that would otherwise clog the chapters.

The [full contents](contents.md) lists every part and chapter, and it is generated
from the navigation, so it cannot drift.

## Next

Go to **[Start here](start-here.md)**. It routes by how much time you have, by which
round you are facing, and by which company.
