# Applied Intuition

> **Why this matters at staff level.** Applied Intuition sells the tooling other companies
> use to build autonomy, and more recently the autonomy stack itself. That inverts the
> usual interview: you are not asked how to make one perception model good, you are asked
> how to make perception development repeatable across customers, vehicle programs and
> domains. Strong signal is thinking in pipelines, evaluation and simulation fidelity
> and less in single-model accuracy.

## TL;DR: the interview card

- **The business shifted from tools to stack.** Simulation and validation tooling for
  autonomy developers, then their own self-driving system for automotive, then defence
  product families. Their 2025 review describes the span as physical AI from sea to space
  ([blog](https://www.appliedintuition.com/blog/2025-year-in-review)).
- **Axion and Acuity** are the defence product families announced in 2025, with Axion
  described as the mission-critical toolchain for collaborative autonomy in contested
  environments, including Axion Sim for effects-based and physics-based modelling and
  Axion RL for training agents ([blog](https://www.appliedintuition.com/blog/axion-and-acuity)).
- **Neural simulation is the technical centrepiece.** Third-party analysis describes
  NeuralSim as generating photorealistic, physics-consistent sensor data to train and
  validate perception, and describes the approach as a hybrid of Gaussian splatting and
  diffusion. Treat that characterisation as third-party, since Applied Intuition has not stated it
  ([Contrary Research](https://research.contrary.com/deep-dive/applied-intuition)).
- **One backbone, many programs.** A 2026 perception posting describes a single
  shared-backbone perception model serving every self-driving program, which is the
  architectural claim most worth being able to discuss
  ([posting](https://job-boards.greenhouse.io/appliedintuition/jobs/4674858005)).
- **Fallback stacks are a named specialty.** A perception role is scoped to fallback
  behaviour, which tells you how they think about safety: a simpler, more verifiable path
  that takes over when the primary one is not trusted
  ([posting](https://jobs.generalcatalyst.com/companies/applied-intuition/jobs/82428454-software-engineer-perception-fallback-stack)).
- **Customers are OEMs.** Reported deals include extending work with Stellantis into
  STLA Brain across a next-generation platform, which means your model ships inside
  someone else's vehicle program on their timeline
  ([AI Magazine](https://aimagazine.com/news/applied-intuition-physical-ai-for-cars-trucks-and-defence)).
- **The interview consequence**: the questions are about generalisation across customers
  and about how you know a change is safe, since you cannot validate by driving every
  customer's fleet yourself.
- **Your round**: a 45-minute initial technical interview. Treat it as a filter on
  fundamentals plus one piece of real depth, not as a full loop.

## 0. Your loop, round by round

| Block | With | What it grades | Prepare with |
|---|---|---|---|
| Initial interview, 45 minutes | Scheduled by Erika Komatsu-Palacios, Recruiting | A short round: background, one or two technical probes into perception depth, and whether you can discuss trade-offs under time pressure. | §3 below, [Part XI perception](../part11-perception-autonomy/index.md) |

Forty-five minutes is not enough for a full design and a full coding exercise, so expect
a conversation with one or two deep probes. Three things to have ready:

**A two-minute version of your strongest perception project**, ending in a number and a
trade-off, never in a description. The interviewer's job in a first round is to
decide whether there is depth to find later.

**One opinion about simulation.** This company sells simulation, so "how would you know
your simulator is good enough" is a natural question and a chance to say something real:
that fidelity only matters relative to the decision you are validating, and that the
measurable version is whether a model's errors in simulation predict its errors on the
road.

**A question about the tools-to-stack transition.** Asking how the perception team
balances a shared backbone against per-customer requirements is a question only someone
who has read their postings would ask.

## 1. The business in one paragraph

Applied Intuition began by selling the development and simulation infrastructure that
autonomy teams need, which gave it a position across many customers' programs at once,
and has since moved into selling autonomy itself: a self-driving system for automotive
OEMs and defence product families for ground, air, sea and space. The consequence for
engineering is that the same perception capability has to work across vehicle platforms,
sensor configurations and customer requirements, and has to be validated largely in
simulation because no single customer's fleet is available for the whole matrix. Public
technical writing is thin: product announcements, a yearly review, and job postings that
describe architecture more concretely than the blog does.

## The ML problems that define the company

| Problem | Why it is hard | Public evidence |
|---|---|---|
| **One perception model across many programs** | Different sensor suites, mounting geometries, operating domains and customer requirements, with one model to maintain. | Perception posting describing a single shared-backbone perception model serving every self-driving program ([posting](https://job-boards.greenhouse.io/appliedintuition/jobs/4674858005)). |
| **Sensor-realistic simulation** | Training and validating perception in simulation requires sensor data whose errors resemble real sensor errors, not merely pretty images. | NeuralSim described as photorealistic and physics-consistent sensor data for perception training and validation (third-party analysis). |
| **Fallback behaviour** | A secondary path that is simpler and more verifiable, and that has to know when to take over. | Perception role scoped to the fallback stack ([posting](https://jobs.generalcatalyst.com/companies/applied-intuition/jobs/82428454-software-engineer-perception-fallback-stack)). |
| **Validation as a product** | Customers buy evidence that a release is safe, so evaluation machinery is revenue. | Axion Sim framed around effects-based and physics-based modelling ([blog](https://www.appliedintuition.com/blog/axion-and-acuity)). |
| **Agent training in simulation** | Closed-loop policies trained in a simulator carry a transfer problem. | Axion RL for training agents (same blog). |
| **Shipping inside an OEM program** | Your release cadence is someone else's, and their hardware is frozen years ahead. | Reported Stellantis work extending into STLA Brain ([AI Magazine](https://aimagazine.com/news/applied-intuition-physical-ai-for-cars-trucks-and-defence)). |

## 2. The stack as publicly described

```mermaid
flowchart LR
  subgraph data["Data and simulation"]
    A["Customer fleet logs<br/>(multiple programs)"] --> B["Scenario extraction"]
    B --> C["Simulation:<br/>physics + effects models"]
    A --> D["Neural reconstruction<br/>and sensor synthesis"]
    D --> C
  end
  subgraph model["Perception development"]
    A --> E["Shared backbone<br/>across programs"]
    C --> E
    E --> F["Per-program heads /<br/>adaptation"]
    F --> G["Primary perception stack"]
    F --> H["Fallback stack:<br/>simpler, verifiable"]
  end
  subgraph ship["Release"]
    G --> I["Closed-loop evaluation<br/>in simulation"]
    H --> I
    I --> J["Evidence package<br/>for the customer program"]
  end
```

**Known**: there are simulation products covering physics-based and effects-based
modelling and an RL product for training agents; a perception posting describes a shared
backbone serving every self-driving program; a separate role owns a fallback stack;
customers are OEMs and defence programs.

**Inferred**: the diagram's arrangement of per-program heads on a shared backbone, the
role of neural reconstruction in the training loop, and the shape of the evidence package.
These follow from the postings and the product descriptions and are not published
architecture. Say so if you draw it.

## 3. Deep dives

### 3.1 A shared backbone serving every program

**The problem.** Each customer program has its own cameras, their own placement, their
own operating domain and their own requirements. The naive answer is a model per program,
which multiplies training, evaluation and maintenance by the number of customers and
makes an improvement in one place unavailable everywhere else.

**The approach.** Share the representation and specialise the thin part: one backbone
trained across all available data, with per-program heads or adapters handling the
differences in sensor geometry and task. The arguments for it are the ones from
[perception foundation models](../part11-perception-autonomy/01-perception-foundation-models.md),
and the adaptation machinery is in
[fine-tuning and LoRA](../part06-llm-training/06-fine-tuning-lora.md). The hard part is
not the architecture, it is the camera geometry: a backbone trained across programs sees
different intrinsics and extrinsics, so either the representation is made
geometry-aware, which is what [multi-camera BEV](../part11-perception-autonomy/02-multi-camera-bev.md)
methods do by lifting into a common frame, or the geometry is normalised at the input.

**The trade-off.** A shared backbone buys cross-program transfer, one place to improve,
and one evaluation suite to trust, and it couples customers: a backbone change touches
every program, which means every program's validation has to re-run before you can ship
to any of them. Per-program models decouple release risk and give up transfer. The
honest statement is that the shared backbone is a bet on validation infrastructure, which
is exactly the infrastructure this company sells.

!!! tip "How to say it in the interview"
    "A shared backbone is really a bet that your validation can keep up, because the
    moment one backbone serves every program, every backbone change needs every program's
    evidence regenerated before anyone can ship. I'd take that bet at a company whose
    core competence is simulation and evaluation, and I'd make the coupling explicit in
    the release process: backbone changes on a slow, fully validated cadence, per-program
    heads on a fast one. The geometry is the part I'd design carefully, since training
    across programs means training across intrinsics and mounting positions, so I'd want
    the representation in a common vehicle frame instead of asking the backbone to
    absorb calibration differences implicitly."

### 3.2 Simulation fidelity, and the only honest way to measure it

**The problem.** Everyone asks whether a simulator is realistic. The question has no
answer in the abstract, because realism is only meaningful relative to the decision the
simulation is being used to make.

**The approach.** Replace the fidelity question with a predictive one: does model
performance in simulation predict model performance on the road, for the slices you care
about? That turns fidelity into a measurable quantity, which is the correlation between
simulated and real error on a set of scenarios you can run in both. The rendering side,
including Gaussian splatting and diffusion-based sensor synthesis, is in
[learned 3D and splats](../part21-zipline-offboard/04-learned-3d-and-splats.md) and
[generative models](../part09-generative/index.md); the closed-loop side is in
[world models](../part11-perception-autonomy/07-world-models.md).

**The trade-off.** Photorealism buys perception transfer and costs compute and build
time, and it can mislead: a renderer that produces beautiful images with the wrong noise
characteristics teaches a detector to rely on cues that real sensors do not provide.
Physics-based sensor models buy correct error structure and look worse. The reason both
appear in their product line is that they answer different questions, and saying which
question you are answering is the senior move.

!!! tip "How to say it in the interview"
    "I'd refuse to answer whether a simulator is realistic and instead ask what decision
    it is supporting, because the answer differs. If I am validating a planner, I need the
    right agent behaviour and I can tolerate crude rendering. If I am validating a
    detector, I need the sensor's noise and dynamic range to be right and I can tolerate
    a simplified world. The metric I'd build is a transfer check: a scenario set I can run
    in simulation and on a test track, and the correlation between the errors. Without
    that number, fidelity is an aesthetic judgement, and with it I can tell a customer
    which claims the simulation supports."

### 3.3 The fallback stack: designing the thing that takes over

**The problem.** A learned perception stack has failure modes you cannot enumerate. A
system that must remain safe needs a second path that is simpler, more verifiable, and
able to bring the vehicle to a safe state. The design question is not only what the
fallback does, it is how the system knows to use it.

**The approach.** Two parts. The fallback itself is built from the most verifiable
components available, typically classical geometry and direct sensor evidence instead of
a large learned model, with a deliberately narrow task: keep the lane, detect the large
obstacle, decelerate safely. The harder part is the trigger, which needs a monitor whose
own reliability is higher than the thing it monitors. Candidate signals: disagreement
between redundant sensors, perception uncertainty, geometric inconsistency across frames,
and out-of-distribution detection on the input. The reliability machinery is in
[uncertainty and reliability](../part13-retrieval-eval-reliability/03-uncertainty-reliability.md),
and the architecture context in
[AV perception design](../part17-ml-system-design/05-perception-system-av.md).

**The trade-off.** A sensitive trigger falls back often, which is safe and unusable,
since a car that pulls over frequently is not a product. An insensitive trigger preserves
the experience and lets failures through. The trigger's operating point is therefore a
product decision with a safety argument attached, and it has to be defended with
measurements on the cases where the primary stack actually fails, which are rare and
therefore mostly simulated.

!!! tip "How to say it in the interview"
    "The fallback is the easy half. The hard half is the monitor, because the monitor has
    to be more trustworthy than the stack it is watching, and that rules out using a model
    of similar complexity to judge it. So I'd build the trigger from signals that are
    cheap and independent: cross-sensor disagreement, geometric inconsistency across
    frames, and an out-of-distribution check on the input. Then the operating point is an
    explicit trade between nuisance fallbacks and missed failures, and I'd set it from
    measured behaviour on the specific failure cases, which mostly means simulated ones,
    and I'd report how many of those cases I actually have, because that number is the
    real limit on the claim."

### 3.4 Shipping inside someone else's vehicle program

**The problem.** An OEM program freezes hardware years before launch, runs its own
validation gates, and has a release calendar you do not control. A model improvement that
needs more compute than the frozen ECU provides is not an improvement.

**The approach.** Treat the compute envelope and the validation gates as requirements
from the start. In practice that means choosing an architecture that fits the oldest
target platform, as in the Verkada chapter's §3.5, keeping a quantised deployment path as
part of the training recipe instead of a post-hoc step, and producing the evidence package
in the form the customer's safety process consumes. The techniques are in
[quantization](../part06-llm-training/05-quantization.md) and
[inference systems](../part14-systems/03-inference-systems.md).

**Where it matters in the interview.** This is the part of the job that is unglamorous
and that senior candidates are expected to have opinions about. Having shipped a model
into hardware you could not change afterwards is the most relevant thing you can say.

## 4. ML system design: perception validation across customer programs

**The prompt.** "A customer program needs evidence that a perception release is safe
enough to ship. Design the system that produces that evidence."

### Clarify and scope

* **What claim are we supporting?** "Detection recall improved" and "this release is safe
  to deploy" need different machinery. Ask, then design for the second.
* **Whose fleet, whose sensors?** One program, or the shared backbone across programs. If
  the latter, the matrix is the problem.
* **What does the customer's process accept?** Evidence has a required form in automotive
  safety work, so ask what artefact is actually consumed.
* **What real-world data exists?** Logs from the customer's fleet, a test track, or
  neither.

### Metrics

| Layer | Metric | Why this one |
|---|---|---|
| Perception | Recall and precision by object class, range band, and operating condition | A single mAP cannot support a safety claim |
| Perception | Error on a frozen regression set, per program | Catches the backbone change that helps on average and hurts one customer |
| Closed loop | Scenario pass rate, with scenarios weighted by exposure and severity | What the planner does with the perception output is the thing that matters |
| Transfer | Correlation between simulated and real error on the dual-run scenario set | The number that licenses every simulated claim |
| Fallback | Nuisance fallback rate and missed-failure rate on the failure corpus | The trigger's operating point, made measurable |
| Coverage | Fraction of the operating domain exercised by the scenario suite | Tells the customer what the evidence does not cover |

### Back-of-envelope

* Suppose 6 programs, 4 sensor configurations each, 8 operating conditions and 200
  scenario families: that is roughly 38,400 scenario-configuration runs per release
  candidate. At 2 minutes of compute per run, about 1,300 compute-hours, which is a few
  hours wall-clock on a few hundred workers. State that arithmetic, because it shows why
  the suite has to be tiered rather than run in full on every commit.
* Tiering follows: a smoke tier of a few hundred runs per commit, a full tier per release
  candidate, and an exhaustive tier per program milestone.

### Data and labels

Mine scenarios from fleet logs rather than authoring them by hand, because the
interesting cases are the ones that actually happened. Cluster logged situations, sample
the rare and hard clusters, and parameterise each into a scenario family so you can sweep
a condition instead of replaying one event. Labels for perception evaluation come from
offline auto-labelling with human review on the slices that drive the claim, which is the
subject of [weak supervision and auto-labelling](../part10-self-supervised/03-weak-supervision-and-auto-labeling.md).

### Model and simulation

Two simulation modes, used for different claims: physics-based sensor models where the
error structure has to be right, and neural reconstruction with learned sensor synthesis
where appearance realism drives perception transfer. Keep the dual-run scenario set
as the bridge between them and the road.

### Serving and workflow

Evaluation is a pipeline, so it needs the properties of one: deterministic replay from a
pinned scenario version and a pinned model version, caching so an unchanged scenario is
not re-run, and an artefact store where any number in the evidence package can be traced
back to the run that produced it. If a customer asks where a number came from, the answer
has to be a link.

### Failure modes to raise before you are asked

* Overfitting to the scenario suite, where the stack improves on the tests and not on the
  road. Mitigate with a held-out scenario set that no model development sees.
* Simulation-only regressions that nobody can reproduce on a vehicle, which erode trust
  in the whole apparatus.
* Backbone coupling, where one change invalidates every program's evidence at once.
* Coverage theatre: a suite that is large and exercises the same conditions repeatedly.
  Report coverage of the operating domain, not scenario count.

!!! tip "How to open this design in the room"
    "I'd separate the claim from the metric before anything else, because 'recall went up'
    and 'this release is safe to ship' need different systems, and the second one is what
    a customer buys. For the second, the spine is a scenario suite mined from fleet logs,
    tiered by cost, run deterministically with pinned model and scenario versions so every
    number in the evidence package is traceable. The number I'd treat as the keystone is
    the correlation between simulated and real error on a small dual-run set, because
    without it nothing in the simulated suite supports a claim about the road. And I'd
    insist on a held-out scenario set that model development never sees, since the fastest
    way to lose this is to optimise against our own tests."

## 5. Likely interview questions

!!! interview "Q1. One backbone or one model per customer program? Defend it."
    **Answer sketch.** §3.1: transfer and a single improvement path against release
    coupling and validation cost. The deciding factor is whether your validation
    infrastructure can regenerate every program's evidence quickly. Resolve with a split
    cadence: slow validated backbone, fast per-program heads. Links:
    [perception foundation models](../part11-perception-autonomy/01-perception-foundation-models.md).

!!! interview "Q2. How do you know your simulator is good enough?"
    **Answer sketch.** §3.2: refuse the abstract question, ask which decision, then make
    it measurable with a dual-run scenario set and the correlation between simulated and
    real error. Name the failure mode of photorealism with wrong noise statistics.

!!! interview "Q3. Design the trigger that hands control to the fallback stack."
    **Answer sketch.** §3.3: independent cheap signals, a monitor more trustworthy than
    the monitored, an explicit operating point between nuisance fallbacks and missed
    failures, and honesty about how few real failure cases you have. Links:
    [uncertainty and reliability](../part13-retrieval-eval-reliability/03-uncertainty-reliability.md).

!!! interview "Q4. A customer's cameras are mounted differently from everyone else's. What changes?"
    **Answer sketch.** Lift into a common vehicle frame so the representation is
    geometry-aware, rather than hoping the backbone absorbs calibration differences.
    Then calibration quality becomes a production dependency and needs monitoring. Links:
    [multi-camera BEV](../part11-perception-autonomy/02-multi-camera-bev.md),
    [sensor fusion](../part11-perception-autonomy/03-sensor-fusion.md).

!!! interview "Q5. Your model improves overall and regresses for one customer. What now?"
    **Answer sketch.** This is the shared-backbone failure, and the per-program frozen
    regression set is what catches it. Options: gate the release for that program, add an
    adapter, or reweight training. Say which you would pick and what evidence would
    change your mind.

!!! interview "Q6. How would you train a policy in simulation and trust it on a vehicle?"
    **Answer sketch.** Domain randomisation over the parameters you do not trust,
    evaluation on held-out scenario families, a transfer check on the dual-run set, and a
    staged deployment where the policy proposes and a verified system constrains. Links:
    [world models](../part11-perception-autonomy/07-world-models.md),
    [RL](../part12-rl/index.md).

!!! interview "Q7. How do you mine scenarios worth simulating out of a fleet's logs?"
    **Answer sketch.** Embed situations, cluster, sample rare and hard clusters, and
    parameterise into families so a condition can be swept. Prioritise by exposure times
    severity rather than by novelty alone. Links:
    [weak supervision and auto-labelling](../part10-self-supervised/03-weak-supervision-and-auto-labeling.md).

!!! interview "Q8. What is the most unglamorous thing about shipping perception to an OEM?"
    **Answer sketch.** The frozen compute envelope and someone else's validation calendar.
    Answer from experience if you have it, which you do.

## 6. What to bring from your background

| Applied Intuition problem | What you have | How to connect it |
|---|---|---|
| Perception across configurations | Multi-camera and 3D detection work | Calibration and frames discipline, and what broke when geometry changed. |
| Evaluation as the product | Recall floors defended per cluster | Your experience quoting per-slice metrics rather than one number is exactly their evidence model. |
| Auto-labelling and mining | Large-scale data pipelines | Mining hard cases from production is the scenario-extraction problem under a different name. |
| Shipping to frozen hardware | Edge deployment | Quantised path as part of the recipe, not an afterthought. |
| Fallback reasoning | Safety-relevant thresholds | Frame the trigger as a measurable operating point with an asymmetric cost. |

## 7. Sources

**Company posts**

* "Axion and Acuity: all-domain vehicle intelligence for the warfighter", describing the defence product families, Axion Sim and Axion RL. [appliedintuition.com/blog/axion-and-acuity](https://www.appliedintuition.com/blog/axion-and-acuity)
* "2025 in review: building physical AI from sea to space". [appliedintuition.com/blog/2025-year-in-review](https://www.appliedintuition.com/blog/2025-year-in-review)
* Products overview. [appliedintuition.com/products](https://appliedintuition.com/products)

**Role descriptions (the most concrete architecture statements available)**

* Perception posting describing a single shared-backbone perception model serving every self-driving program. [job-boards.greenhouse.io/appliedintuition/jobs/4674858005](https://job-boards.greenhouse.io/appliedintuition/jobs/4674858005)
* Software Engineer, Perception (Fallback Stack). [jobs.generalcatalyst.com/companies/applied-intuition/jobs/82428454-software-engineer-perception-fallback-stack](https://jobs.generalcatalyst.com/companies/applied-intuition/jobs/82428454-software-engineer-perception-fallback-stack)
* Perception Engineer, Defense (all-domain). [jobs.a16z.com/jobs/applied-intuition](https://jobs.a16z.com/jobs/applied-intuition/a2ddad24-2147-406f-81c9-a88f8acc77c2--perception-engineer-defense-all-domain)
* Second perception posting. [job-boards.greenhouse.io/appliedintuition/jobs/4693432005](https://job-boards.greenhouse.io/appliedintuition/jobs/4693432005)

**Third-party analysis (clearly labelled as such)**

* Contrary Research deep dive, including the NeuralSim description and the Gaussian-splatting-plus-diffusion characterisation. [research.contrary.com/deep-dive/applied-intuition](https://research.contrary.com/deep-dive/applied-intuition)
* AI Magazine on the physical-AI positioning and the reported Stellantis STLA Brain work. [aimagazine.com/news/applied-intuition-physical-ai-for-cars-trucks-and-defence](https://aimagazine.com/news/applied-intuition-physical-ai-for-cars-trucks-and-defence)
* Sacra on the platform shift. [sacra.com](https://sacra.com/chat/h/e61bfdb6-edf1-4bc7-8ad7-d647e33b68bb/)

**A note on these sources.** Applied Intuition publishes no research papers and no
engineering blog with architecture detail. The NeuralSim characterisation and the
end-to-end white-box description of their automotive stack come from third-party
analysts, so attribute them that way in the room. Job postings are the most specific
first-party statements about architecture available, which is worth knowing and also
worth treating as intent instead of as shipped fact.
