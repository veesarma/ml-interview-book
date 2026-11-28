# GM Embodied AI

> **Why this matters at staff level.** GM is the only company in your pipeline with a
> large production fleet already generating supervised data at scale: roughly 700,000
> Super Cruise vehicles and more than 800 million hands-free miles, by their own March
> 2026 figures. The eyes-off program is a bet that this fleet becomes a data engine. The
> interview question behind every other question is therefore how you turn hundreds of
> millions of miles into a trained model, and how you prove the result is safe enough to
> remove the driver's eyes from the road.

## TL;DR: the interview card

- **The roles**: Senior ML Engineer, Embodied AI Scaling Foundations (JR-202605031) and
  Senior ML Engineer, Perception and Embodied AI (JR-202606689). "Scaling foundations" in
  a job title means data and training infrastructure, not model research.
- **The program**: GM announced eyes-off driving for 2028 on the Cadillac Escalade IQ,
  built on Super Cruise ([GM engineering, March 2026](https://engineering.gm.com/home.detail.html/Pages/news/us/en/engineering/2026/mar/0312-Building-driver-future-autonomy.html)).
- **The published architecture, in one sentence**: lidar, radar and cameras build the
  perception layer, real-world driving data trains the decision-making model, and
  high-fidelity simulation validates performance across rare or hazardous scenarios
  ([GM newsroom, October 2025](https://news.gm.com/home.detail.html/Pages/news/us/en/2025/oct/1022-AI-GM-launch-eyes-off-driving-conversational-AI.html)).
- **The fleet is the asset**: nearly 700,000 Super Cruise-enabled vehicles having driven
  more than 800 million hands-free miles across 23 models in North America (March 2026
  engineering post). Other reports cite larger mileage figures, so quote GM's own number
  and note that figures vary.
- **Cruise is now inside GM**: a September 2026 post describes combining Super Cruise's
  production scale with Cruise's expertise in AI development and complex testing
  ([GM newsroom](https://news.gm.com/home.detail.html/Pages/topic/us/en/2026/sep/0904-eyes-off-driving.html)).
- **The sensor position differs from Tesla's**: GM names lidar and radar alongside
  cameras, so the redundancy argument from the [Waymo chapter](../part18-company-deep-dives/waymo.md)
  applies more than the camera-only argument from the [Tesla chapter](../part18-company-deep-dives/tesla.md).
- **The hard problem is the liability transition**: hands-off with eyes-on tolerates a
  perception failure the driver catches. Eyes-off does not, which changes the required
  evidence by orders of magnitude, well past a percentage improvement.
- **Your stage**: a technical and functional screen, scheduled through their automated
  system and rescheduled more than once, so confirm the slot and treat it as a
  fundamentals-plus-depth filter.

## 0. Your loop, round by round

| Block | What it grades | Prepare with |
|---|---|---|
| **Technical and functional assessment** (screen) | Fundamentals plus one area of depth, with "functional" usually meaning whether your experience matches the role's scope. For a scaling-foundations role, expect data and training infrastructure questions as much as modelling ones. | §3, §4 below, [distributed training](../part14-systems/01-distributed-training.md), [training systems](../part14-systems/02-training-systems.md) |

Three preparation notes.

**Read the role title literally.** "Embodied AI Scaling Foundations" points at the
infrastructure that makes training at fleet scale possible: data ingestion, mining,
labelling, training throughput, evaluation harnesses. If you lead with model architecture
you are answering a different job's question.

**Have the fleet arithmetic ready.** A candidate who can say what 800 million miles means
in terabytes, in interesting events, and in labelling cost is immediately credible for
this role. §4 does that arithmetic.

**Know the Cruise history and handle it straight.** GM wound down Cruise's robotaxi
program and redirected the work into personal autonomy, and the September 2026 post
frames the current effort as combining Super Cruise's scale with Cruise's AI and testing
expertise. If it comes up, treat it as the strategic reason this team exists.

## 1. The business in one paragraph

GM sells vehicles to individuals, which makes its autonomy problem different from a
robotaxi operator's in two ways that drive every technical decision. The hardware has to
be affordable at consumer volume and frozen years before launch, and the vehicle operates
wherever the owner drives, with no mapped geofence to fall back on. In exchange, GM gets
something no robotaxi company has: a fleet of hundreds of thousands of vehicles already
driving hands-off and generating data in the exact conditions the next system must
handle. The published strategy is to use that data to train the decision-making model and
high-fidelity simulation to validate the rare cases, with eyes-off arriving in 2028 on a
flagship vehicle. Public technical detail is thin, so this loop rewards reasoning about
data engines and validation over recall of papers.

## The ML problems that define the team

| Problem | Why it is hard | Public evidence |
|---|---|---|
| **Turning fleet miles into training data** | Hundreds of millions of miles are mostly uneventful, so value is concentrated in rare events you have to find before you can use them. | October 2025 announcement: real-world driving data trains the decision-making model. |
| **Validating rare and hazardous scenarios** | The events that decide eyes-off safety are too rare to encounter enough times on the road. | Same announcement: high-fidelity simulation validates performance across rare or hazardous scenarios. |
| **Multi-sensor perception on consumer-cost hardware** | Lidar, radar and cameras at consumer price and consumer compute, frozen before launch. | Same announcement names lidar, radar and cameras as building the perception layer. |
| **Removing the driver's attention** | Eyes-off shifts the fallback from a human to the system, which changes the evidence requirement qualitatively. | Eyes-off targeted for 2028 on the Escalade IQ (March 2026 engineering post); "Building trust in eyes-off driving" (September 2026). |
| **Operating beyond a geofence** | A consumer vehicle drives wherever its owner goes, so the operating domain is far wider than a mapped service area. | Super Cruise across 23 models in North America (March 2026 post). |
| **Scaling training throughput** | A model trained on fleet-scale data needs the infrastructure a "scaling foundations" role implies. | Role titles and an embodied-AI data-scaling internship posting in Sunnyvale. |

## 2. The stack as publicly described

```mermaid
flowchart LR
  subgraph fleet["Production fleet (~700k vehicles)"]
    A["Cameras + radar + lidar"] --> B["Perception layer<br/>on-vehicle"]
    B --> C["Hands-off driving<br/>(Super Cruise today)"]
    C --> D["Event triggers:<br/>disengagements, interventions,<br/>rare conditions"]
  end
  subgraph engine["Data engine"]
    D --> E["Upload under bandwidth budget"]
    E --> F["Mining and clustering:<br/>find the rare cases"]
    F --> G["Labelling / auto-labelling"]
    G --> H["Training set"]
  end
  subgraph train["Training and validation"]
    H --> I["Decision-making model<br/>trained on real driving data"]
    F --> J["Scenario library"]
    J --> K["High-fidelity simulation:<br/>rare and hazardous cases"]
    I --> K
    K --> L["Evidence for eyes-off release"]
  end
```

**Known**: the three-part description of perception from lidar, radar and cameras,
training the decision model on real-world driving data, and validating in high-fidelity
simulation; the fleet scale; the 2028 eyes-off target on a named vehicle; the combination
of Super Cruise production scale with Cruise's AI and testing expertise.

**Inferred**: everything in the data-engine box. Triggered upload, mining, clustering and
auto-labelling are how a fleet data engine is built, and Tesla and Waymo have described
their own versions publicly, but GM has not published theirs. Label it as inference and
say that you would want to know their bandwidth budget per vehicle, because that number
decides the design.

## 3. Deep dives

### 3.1 The data engine: finding the 0.01% of miles that matter

**The problem.** 800 million hands-free miles is an enormous number and a misleading one.
Almost all of it is a lane-centred vehicle on a clear highway, which the system already
handles. The training value sits in a tiny fraction: disengagements, near-misses, unusual
agents, construction, weather, odd geometry. You cannot upload everything, so the fleet
has to decide what is interesting on the vehicle, before it knows what the model needs.

**The approach.** Triggered collection. Cheap on-vehicle detectors fire on proxies for
interest: driver intervention, hard braking, perception uncertainty above a threshold,
disagreement between sensors, a tracked object behaving unusually, or an out-of-
distribution score on the input. Each trigger uploads a short clip plus metadata. Then
clustering in an embedding space to find what you already have too much of, and sampling
the sparse clusters. The machinery is in
[weak supervision and auto-labelling](../part10-self-supervised/03-weak-supervision-and-auto-labeling.md)
and [self-supervised learning](../part10-self-supervised/01-self-supervised-learning.md);
the fleet-learning precedent is in the
[Tesla chapter](../part18-company-deep-dives/tesla.md).

**The trade-off.** Triggered collection buys a dataset dense in useful events at a
bandwidth cost you can afford, and it biases the dataset towards whatever your triggers
can detect, which means the failures you cannot detect remain invisible. The honest
mitigation is a small random sample uploaded alongside the triggered data, which is the
only way to estimate what the triggers are missing. Say that out loud, because it is the
part most candidates skip and it is the part a data-infrastructure interviewer is
listening for.

!!! tip "How to say it in the interview"
    "The design constraint is that the vehicle has to decide what is interesting before
    anyone knows what the model needs, so I'd build triggers on proxies, intervention,
    perception uncertainty, cross-sensor disagreement, and accept that this biases the
    dataset towards detectable failures. The thing I'd insist on is a small uniformly
    random upload stream running in parallel, maybe a fraction of a percent, because
    that is the only unbiased estimate of what the triggers are missing. Without it, you
    find out about a failure mode when a customer does. I'd also treat the trigger set as
    a versioned artefact with its own release process, since changing a trigger silently
    changes the distribution of everything collected afterwards."

### 3.2 Eyes-on to eyes-off: why the evidence requirement changes shape

**The problem.** Super Cruise is hands-off and eyes-on, so the driver is the fallback for
every perception and planning failure. Eyes-off removes that fallback. The failure rate
the system must achieve does not improve by a factor of two, it has to clear a bar set by
the fact that nobody is watching.

**The approach.** The structure that makes such a claim arguable is a safety case: an
explicit argument, decomposed into claims, each supported by evidence, with the
assumptions stated. The [Waymo chapter](../part18-company-deep-dives/waymo.md) covers the
published version of this discipline, and it is the right reference for a GM
conversation because GM's own public framing, trust in eyes-off driving, is pointing at
the same problem. The statistical difficulty is that demonstrating a rare-event rate
needs exposure inversely proportional to the rate, which is why simulation carries the
rare cases and road miles validate the simulation.

**The trade-off.** A geofenced eyes-off release buys a tractable validation problem and
limits the product. A broad release buys the product and makes the operating domain
enormous, which is the harder claim to defend. GM's consumer position pushes towards
breadth, so expect the first eyes-off release to be bounded by road type and conditions
rather than by geography, and be ready to say why that is the sensible decomposition.

!!! tip "How to say it in the interview"
    "Going eyes-off changes the kind of claim you have to make, not the size of it. With
    eyes-on, the driver absorbs perception failures and the metric that matters is how
    often the system asks for help. With eyes-off there is no one to ask, so you need an
    argument structured as a safety case: the operating domain stated precisely, the
    hazards enumerated, and evidence per hazard. The statistics force the architecture:
    you cannot drive enough miles to demonstrate a rare failure rate directly, so
    simulation has to carry the rare cases and the road miles have to be spent validating
    that the simulation is predictive. That is also why I'd expect a first release bounded
    by road type and weather rather than by geography, since a consumer car cannot be
    geofenced the way a robotaxi can."

### 3.3 Multi-sensor perception at consumer cost

**The problem.** GM names lidar, radar and cameras. Lidar at consumer price and consumer
compute is a different component from a robotaxi's sensor, and the compute budget on a
production ECU is a fraction of a development vehicle's.

**The approach.** The fusion mathematics is in
[sensor fusion](../part11-perception-autonomy/03-sensor-fusion.md) and the shared-frame
representation in [multi-camera BEV](../part11-perception-autonomy/02-multi-camera-bev.md).
Where redundancy lives is the decision that shapes the safety case. A single fused model that
consumes all three sensors is accurate and fails in a correlated way across modalities; a
fused primary with an independent single-modality fallback path gives you an argument for
graceful degradation, which is exactly what a safety case needs. That is the same
structure as Applied Intuition's fallback stack in the
[previous chapter](05-applied-intuition.md).

**The trade-off.** Redundancy costs compute and money per vehicle, multiplied by consumer
volume, which is a far harsher multiplier than a robotaxi fleet's. Removing a modality
saves cost and removes an evidence path from the safety case. The way to argue it is per
hazard: which hazards does each sensor uniquely cover, and what does the case look like
without it.

!!! tip "How to say it in the interview"
    "I'd argue the sensor suite hazard by hazard instead of by average accuracy, because
    that is the form the safety argument takes. Radar earns its place on velocity in poor
    visibility, lidar on unambiguous geometry for the obstacle you have never seen before,
    cameras on semantics. Then the question is what the case looks like if one is blinded,
    and that pushes me towards a fused primary plus a single-modality fallback path,
    because correlated failure across a single fused model is the thing that makes
    graceful degradation unprovable. At consumer volume I'd have to defend each sensor's
    cost per vehicle against the specific hazards it covers, and I'd rather have that
    argument explicitly than discover it during a program review."

## 4. ML system design: the fleet data engine for eyes-off

**The prompt.** "You have 700,000 vehicles driving hands-off. Design the system that
turns their miles into the training and validation data for an eyes-off release."

### Clarify and scope

* **Bandwidth per vehicle per month?** This single number sets everything. Ask it first,
  and if there is no answer, assume a few hundred megabytes and say so.
* **What may leave the vehicle?** Customer data from private vehicles is a consent and
  regulatory question before it is an engineering one.
* **What is the target domain for the first eyes-off release?** Highway only, or more. It
  decides what you collect.
* **Who labels, and what is the budget?** Labelling cost usually dominates and is the
  real constraint on dataset size.
* **Is the on-vehicle compute available for triggers?** Triggers run on a frozen ECU
  alongside the driving stack.

### Metrics

| Layer | Metric | Why this one |
|---|---|---|
| Collection | Useful events per gigabyte uploaded | The efficiency number the whole engine optimises |
| Collection | Trigger precision and the estimated recall from the random sample | Precision you can measure; recall needs the unbiased stream |
| Dataset | Coverage of the operating domain by condition, with cell counts | Shows what the dataset cannot support a claim about |
| Dataset | Redundancy, which is the fraction of clips in already-dense clusters | Stops you paying to label the same highway twice |
| Labelling | Cost per labelled event and auto-label agreement with human review | Decides how far the budget stretches |
| Model | Error on held-out rare-event slices, not the aggregate | The aggregate is dominated by easy miles |
| Validation | Correlation between simulation and road outcomes on dual-run scenarios | The bridge that licenses simulated evidence |

### Back-of-envelope

Say the assumptions, then compute.

* 700,000 vehicles, assume 1,200 hands-free miles each per year, which is roughly the
  order implied by 800 million cumulative miles across the fleet's life.
* Raw sensor data is the killer: 8 cameras at 1080p and 30 fps compressed to about 4
  Mbit/s each is roughly 4 GB per hour, plus radar and lidar. Uploading all of it from one
  vehicle for one hour a day is about 120 GB per vehicle per month, so 700,000 vehicles
  is on the order of 10^8 GB per month. Not possible, and that is the point of the
  arithmetic: you have to say it out loud to justify triggered collection.
* At 200 MB per vehicle per month, the fleet budget is about 140 TB per month. At 20 MB
  per triggered clip that is 7 million clips per month, which is far more than you can
  label and roughly the right order for mining.
* Labelling at even one dollar per clip would be seven million dollars a month, so
  auto-labelling with human review on a sampled subset is not an optimisation, it is the
  only viable design.

That chain of three numbers, upload impossible, 140 TB affordable, labelling budget
binding, is the answer to this design question. Lead with it.

### Data and labels

Triggered clips plus a small random stream. Cluster in an embedding space and sample
inversely to density, so the dataset buys information rather than volume. Auto-label with
an offline model much larger than the on-vehicle one, since offline you have no latency
budget; human-review the slices that support safety claims. Keep a frozen evaluation set
that never enters training, drawn from the random stream so it is unbiased.

### Model

The published description has perception from three sensors feeding a decision-making
model trained on real driving data. For the screen, the defensible position is a
modular stack with learned components and an inspectable interface between perception and
planning, because the safety case needs to attribute a failure to a stage. Note the
alternative honestly: an end-to-end policy may perform better and is harder to argue
about, which is the trade GM's competitors have made differently.

### Training and infrastructure

This is the part the role title points at. Data loading at fleet scale, sharded storage
near the compute, deterministic data versioning so a model can be reproduced, and
throughput measured as examples per second per dollar rather than as GPU utilisation.
The machinery is in [distributed training](../part14-systems/01-distributed-training.md)
and [training systems](../part14-systems/02-training-systems.md).

### Validation and rollout

Simulation carries the rare cases, with the scenario library mined from the same fleet
data. The road miles are spent establishing that the simulation predicts reality on
scenarios runnable in both. Rollout is shadow-mode first: the eyes-off stack runs on
production vehicles without authority, and its decisions are compared against what the
human and the hands-off stack did, which is the cheapest large-scale evidence available
to a company with this fleet.

### Failure modes to raise before you are asked

* Trigger bias, where the failures you cannot detect stay invisible. The random stream is
  the only defence.
* Dataset redundancy, which quietly spends the entire labelling budget on the easy case.
* Distribution shift from the triggers themselves changing, which makes datasets collected
  at different times incomparable unless trigger versions are recorded.
* Shadow-mode disagreement that is not a failure, since the human and the stack can both
  be right. Disagreement is a mining signal, not a metric.
* Privacy and consent, which bound the whole engine and should be raised by you rather
  than by them.

!!! tip "How to open this design in the room"
    "I'd start with the bandwidth arithmetic, because it eliminates the obvious design.
    Eight cameras compressed is a few gigabytes an hour, so uploading even an hour a day
    from 700,000 vehicles is on the order of a hundred million gigabytes a month, which
    is not a system anyone builds. At a couple of hundred megabytes per vehicle per month
    I get around 140 terabytes, which is affordable and is maybe seven million clips, and
    then labelling becomes the binding constraint rather than bandwidth. So the design is
    triggered collection, mining by cluster density, auto-labelling with human review
    where safety claims depend on it, plus a small random stream so I can estimate what my
    triggers are missing. And since you already have the fleet, I'd push hard on shadow
    mode as the main evidence engine: run the eyes-off stack without authority and compare
    its decisions against what actually happened."

## 5. Likely interview questions

!!! interview "Q1. How do you decide what a vehicle uploads?"
    **Answer sketch.** §3.1 and §4: triggers on interpretable proxies, cluster-density
    sampling, a random stream for unbiased estimation, trigger versioning. Lead with the
    bandwidth arithmetic.

!!! interview "Q2. What changes technically when you go from eyes-on to eyes-off?"
    **Answer sketch.** §3.2: the fallback moves from human to system, the claim becomes a
    safety case, the statistics force simulation for rare events and road miles for
    validating simulation, and the operating domain has to be stated precisely. Links:
    [Waymo](../part18-company-deep-dives/waymo.md),
    [uncertainty and reliability](../part13-retrieval-eval-reliability/03-uncertainty-reliability.md).

!!! interview "Q3. Lidar, radar and cameras at consumer cost. Justify each one."
    **Answer sketch.** §3.3: argue hazard by hazard, not by aggregate accuracy, and
    design for graceful degradation with an independent fallback path. Links:
    [sensor fusion](../part11-perception-autonomy/03-sensor-fusion.md).

!!! interview "Q4. Your aggregate detection metric improves and the rare-event slices regress. What do you do?"
    **Answer sketch.** The aggregate is dominated by easy highway miles, so it was never
    the right metric. Hold the release on the slice metrics, check whether the training
    mix shifted towards dense clusters, and reweight. Then fix the process by making slice
    metrics the gate. Links: [evaluation](../part13-retrieval-eval-reliability/02-evaluation.md).

!!! interview "Q5. Design the training infrastructure for fleet-scale data."
    **Answer sketch.** Sharded storage near compute, a data loader that is not the
    bottleneck, deterministic dataset versioning for reproducibility, checkpointing and
    failure recovery, and throughput measured per dollar. Links:
    [distributed training](../part14-systems/01-distributed-training.md),
    [training systems](../part14-systems/02-training-systems.md).

!!! interview "Q6. How would you use the existing fleet to evaluate a system that is not allowed to drive yet?"
    **Answer sketch.** Shadow mode, with disagreement treated as a mining signal rather
    than an error rate, plus the honest limitation that shadow mode cannot evaluate the
    consequences of actions never taken, which is the case for simulation.

!!! interview "Q7. Modular stack or end-to-end policy for eyes-off?"
    **Answer sketch.** Argue from the safety case: a modular stack lets you attribute a
    failure to a stage and support per-hazard claims; an end-to-end policy may be more
    capable and is harder to argue about. Take a position, name what would change your
    mind, and reference how differently Tesla and Waymo have answered this. Links:
    [Tesla](../part18-company-deep-dives/tesla.md), [Waymo](../part18-company-deep-dives/waymo.md).

!!! interview "Q8. Customer vehicles are private. How does that constrain the data engine?"
    **Answer sketch.** Consent scope, on-vehicle redaction of faces and plates before
    upload, retention limits, and the fact that a clip is evidence about a customer's
    driving as well as about the road. Raise it unprompted.

## 6. What to bring from your background

| GM problem | What you have | How to connect it |
|---|---|---|
| Fleet data engine | Large-scale perception data pipelines | Mining by embedding density, auto-labelling with human review, and the random-sample discipline. This is the heart of the role. |
| Rare-event metrics | Recall floors per cluster | You have defended per-slice thresholds to stakeholders, which is exactly the eyes-off evidence conversation at smaller stakes. |
| Edge compute budgets | Models on frozen hardware | Triggers have to run alongside the driving stack on a production ECU. |
| Multi-sensor and 3D | 3D detection work | Hazard-by-hazard sensor justification and calibration as a production dependency. |
| Training throughput | ML systems ownership | Examples per second per dollar, deterministic dataset versioning, reproducibility. |

## 7. Sources

**GM first-party**

* "Building the driver of the future: autonomy at GM" (GM Engineering, March 2026): eyes-off debuting in 2028 on the Cadillac Escalade IQ, nearly 700,000 Super Cruise-enabled vehicles, more than 800 million hands-free miles, 23 models in North America. [engineering.gm.com](https://engineering.gm.com/home.detail.html/Pages/news/us/en/engineering/2026/mar/0312-Building-driver-future-autonomy.html)
* "GM to launch eyes-off driving and conversational AI" (October 2025): lidar, radar and cameras build the perception layer, real-world driving data trains the decision-making model, high-fidelity simulation validates rare or hazardous scenarios. [news.gm.com](https://news.gm.com/home.detail.html/Pages/news/us/en/2025/oct/1022-AI-GM-launch-eyes-off-driving-conversational-AI.html)
* "GM announces eyes-off driving, conversational AI, and unified software platform" (October 2025). [news.gm.com](https://news.gm.com/home.detail.html/Pages/news/us/en/2025/oct/1022-UM-GM-eyes-off-driving-conversational-AI-unified-software-platform.html)
* "Building trust in eyes-off driving at GM" (September 2026): combining Super Cruise production scale with Cruise's AI development and complex testing expertise. [news.gm.com](https://news.gm.com/home.detail.html/Pages/topic/us/en/2026/sep/0904-eyes-off-driving.html)

**Press coverage**

* "GM to introduce eyes-off, hands-off driving system in 2028" (TechCrunch, October 2025). [techcrunch.com](https://techcrunch.com/2025/10/22/gm-to-introduce-eyes-off-hands-off-driving-system-in-2028)
* "GM plans eyes-off self-driving car system in AI advancement" (Axios, October 2025). [axios.com](https://www.axios.com/2025/10/22/gm-self-driving-cars-ai)
* "GM targets personal autonomy as Super Cruise rolls out to more models" (WardsAuto), which cites a larger hands-free mileage figure than GM's own post. [wardsauto.com](https://www.wardsauto.com/news/gm-targets-personal-autonomy-as-super-cruise-rolls-out-to-more-models/833794/)
* "GM to integrate Google Gemini" (Constellation Research). [constellationr.com](https://www.constellationr.com/insights/news/gm-integrate-google-gemini-delivered-unified-software-defined-vehicle-architecture)

**Related chapters in this book**

* [Tesla](../part18-company-deep-dives/tesla.md) for the fleet-learning and camera-only position, [Waymo](../part18-company-deep-dives/waymo.md) for the safety case and redundancy position
* [AV perception system design](../part17-ml-system-design/05-perception-system-av.md)
* [Distributed training](../part14-systems/01-distributed-training.md) and [training systems](../part14-systems/02-training-systems.md)

**A note on these sources.** GM publishes product and program announcements, not
architecture. Mileage and fleet figures differ between GM's own post and press coverage,
so quote GM's numbers and say that reported figures vary. Everything in the data-engine
section of this chapter is reasoning from the constraints, labelled as such in the text.
