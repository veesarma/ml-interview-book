# Anduril

> **Why this matters at staff level.** Anduril publishes almost no engineering writing, so
> this loop cannot be prepared by reading their papers. It is prepared by knowing the
> problem their products imply: detect, track and intercept small aircraft from a sensor
> on a tower or on another aircraft, with power and mass budgets set by the airframe, in
> places with no network and no second chance. Strong signal is deriving the design from
> the physics and the constraints, and being explicit about which parts of their stack
> you are guessing at.

## TL;DR: the interview card

- **The product shape**: Lattice is the software layer that fuses sensors and drives
  effectors. Press coverage of the US Army selection describes Lattice performing
  autonomy-enhanced fire control, distributed tracking across sensors and systems, and
  optimisation of target engagement sequences
  ([army-technology](https://www.army-technology.com/news/anduril-lattice-us-army-uas/)).
- **The canonical loop**: a seven-day trial at Yuma Proving Grounds is described as
  Lattice integrating a sensor and an effector to autonomously detect, track and
  intercept unmanned aerial systems (same coverage). Detect, track, intercept is the
  pipeline to be able to design on a whiteboard.
- **Counter-UAS pairs a tower with an interceptor**: a 2020 Software Engineering Daily
  interview with an Anduril engineer describes an interceptor drone and a sentry tower
  that have to work together in real time
  ([transcript PDF](https://softwareengineeringdaily.com/wp-content/uploads/2020/08/SED1123-Anduril.pdf)).
- **What perception roles own**: postings list visual perception, SLAM, motion planning,
  controls and state estimation, and integrating machine learning and computer vision
  algorithms into Lattice
  ([Senior Software Engineer, Perception](https://job-boards.greenhouse.io/andurilindustries/jobs/5124926007)).
- **The physics that decides the design**: a small drone at a kilometre subtends a few
  pixels. Detection is a small-object problem at long range against sky and clutter, and
  the useful signal is often motion across frames instead of appearance in one frame.
- **The constraint that decides the architecture**: size, weight and power on the
  airframe, plus degraded or absent network, which pushes the loop on-board and makes
  latency a control problem, not a serving problem.
- **The evaluation problem**: engagements are rare, expensive and classified, so you
  argue from simulation, hardware-in-the-loop and ranges, and you have to say how
  simulation-to-real gap is measured.
- **Your loop is five technical blocks plus a HackerRank round**, Tuesday 8 December,
  Costa Mesa, with proof of US person status required at the desk.
- **Say "I am inferring" often.** The public record is press releases and job postings.
  The people interviewing you know the real architecture and will notice invented detail.

## 0. Your loop, round by round

Tuesday 8 December, 08:45 arrival at 1400 Anduril, Costa Mesa. Five interview blocks,
lunch in the middle, a greet and a walkout. The schedule names interviewers but not
subjects, which is normal for defence loops and means you prepare by block shape rather
than by topic.

| Time | Block | With | Most likely shape | Prepare with |
|---|---|---|---|---|
| 08:45 | Greet | Shannon Billie | Logistics, badge, NDA. | Bring ID proving US person status |
| 09:00 | Technical 1 | Kirill Kravchuk | Coding, probably the HackerRank link. | [Coding canon](../part16-coding-canon/index.md), [timed drills](../part16-coding-canon/03-timed-drills.md) |
| 10:00 | Technical 2 (two interviewers) | Emily Barbour, Srijan Duggal | Two-on-one usually means breadth: perception depth plus design. | §3 below, [AV perception design](../part17-ml-system-design/05-perception-system-av.md) |
| 11:15 | Lunch | Anton King | Still an interview, in the sense that it is reported on. Ask real questions. | §5 |
| 12:00 | Technical 3 | Steven Case | Systems or deployment depth. | [Inference systems](../part14-systems/03-inference-systems.md) |
| 13:00 | Technical 4 | Kevin Christensen | Often the hiring-manager or bar-raiser block: ownership, judgement, a hard trade-off you made. | [Project deep dive](../part20-project-deep-dive/index.md), [behavioural](../part20-project-deep-dive/04-behavioral-leadership.md) |
| 14:00 | Walkout | Michael Vergara | | |

Three things to do with that.

**Take the HackerRank link seriously and early.** A link sent in advance usually means a
timed coding exercise in a browser, with no conversational whiteboard. Practise in
the browser, not in your editor, because the absence of your own tooling is the part that
costs people time.

**Prepare one perception story you can tell at three depths.** The two-interviewer block
and the hiring-manager block will both reach for your own work, and you need a version
that fits in two minutes, one that fits in ten with the architecture on the board, and
one that survives twenty minutes of "why not the other thing".

**Have questions that only an Anduril engineer could answer.** Lunch and the walkout are
where a candidate either sounds like they have thought about the problem or sounds like
they are interviewing anywhere. Good ones: how much of the loop runs on-board versus on
the tower, how they decide what to simulate, how perception is evaluated when real
engagements are scarce, what breaks first when the network degrades.

!!! warning "What is different about a defence loop"
    Expect to be unable to learn specifics in advance, and expect the interviewers to be
    unable to tell you some answers. Do not treat a vague answer as evasion. Also expect
    questions about working with physical hardware and field deployment. Saying "I have
    shipped models into a device I could not reach after it left the building" is worth
    more here than a benchmark number.

## 1. The business in one paragraph

Anduril builds defence hardware and the software that coordinates it, selling whole systems: sentry towers, counter-drone interceptors, autonomous aircraft
and submersibles, all tied together by Lattice, which fuses sensor feeds into a common
picture and tasks effectors against it. The company's commercial argument is that
software-defined systems can be fielded and updated faster than traditional defence
procurement allows, which puts unusual weight on the deployment and update story for any
model. Unlike the autonomy companies in Part XVIII, Anduril publishes no research
papers, no datasets and no engineering blog that survives a search, so your preparation
is their press record, their job postings, two podcast interviews and first-principles
reasoning about the problem.

## The ML problems that define the company

| Problem | Why it is hard | Public evidence |
|---|---|---|
| **Detect a small aircraft at long range** | A consumer drone at 1 km covers a handful of pixels, against bright sky, cloud edges, birds and background clutter. Appearance carries little signal at that size. | Army coverage of Lattice counter-UAS: autonomously detect, track and intercept UAS ([army-technology](https://www.army-technology.com/news/anduril-lattice-us-army-uas/)); computer-vision-based platform framing ([imveurope](https://www.imveurope.com/article/us-army-selects-andurils-computer-vision-based-lattice-platform-counter-uas)). |
| **Track through gaps, across sensors, across platforms** | Detections drop out; multiple sensors see the same object; tracks must be unified without duplicating or splitting targets. | Lattice features described as distributed tracking across sensors and systems (same coverage). |
| **Close the loop on-board under SWaP limits** | An interceptor cannot wait on a cloud round-trip, and the compute budget is set by mass and power. | SED interview describing an interceptor drone and sentry tower working together in real time ([PDF](https://softwareengineeringdaily.com/wp-content/uploads/2020/08/SED1123-Anduril.pdf)). |
| **Operate with degraded or no network** | Contested environments remove the assumption of connectivity, which breaks most cloud-shaped ML architectures. | Applied-side framing of collaborative autonomy in contested environments is industry-wide; Anduril's own public statements are product-level. |
| **State estimation and SLAM on moving platforms** | Position and attitude must be estimated without reliable GPS. | Perception postings list SLAM and state estimation alongside visual perception ([posting](https://job-boards.greenhouse.io/andurilindustries/jobs/5124926007)). |
| **Evaluate a system whose real events are rare** | You cannot collect a balanced dataset of intercepts. | Public evidence is trial-based: the Yuma Proving Grounds seven-day trial framing. |

## 2. The stack as publicly described, and where inference starts

```mermaid
flowchart LR
  subgraph edge["Sensor platform (tower or aircraft)"]
    A["EO / IR cameras,<br/>radar, RF"] --> B["Detection:<br/>small-object, motion-first"]
    B --> C["Local tracker:<br/>associate, filter, predict"]
    C --> D["State estimation /<br/>SLAM on moving platforms"]
  end
  subgraph lattice["Lattice"]
    C --> E["Distributed track fusion<br/>across sensors and systems"]
    E --> F["Classification and<br/>threat assessment"]
    F --> G["Engagement sequencing<br/>(autonomy-enhanced fire control)"]
  end
  subgraph effector["Effector"]
    G --> H["Interceptor tasking"]
    H --> I["Terminal guidance<br/>on-board, closed loop"]
  end
  J["Human operator"] --- G
```

**Known from public sources**: Lattice fuses sensors into a common picture, performs
distributed tracking across sensors and systems, does autonomy-enhanced fire control and
engagement sequencing; a counter-UAS deployment pairs a sentry tower with an interceptor
that must coordinate in real time; perception roles cover visual perception, SLAM,
motion planning, controls and state estimation.

**Inferred, and to be labelled as such**: the split of detection and tracking between
platform and Lattice, the sensor modalities in any specific product, whether terminal
guidance is learned or classical, and every number. The diagram above is the architecture
the problem implies, not an architecture Anduril has published. Say that sentence in the
room if you draw it.

## 3. Deep dives

### 3.1 Small-object detection at range: motion before appearance

**The problem.** Detection difficulty here is set by pixels on target. A 0.5 m drone at
1 km through a lens with a 1.5 mrad instantaneous field of view covers roughly a third
of a pixel; widen the aperture and narrow the field of view and you buy pixels at the
cost of search area. Standard detectors are trained and evaluated on objects tens of
pixels across, and both their anchors and their feature strides are wrong for this
regime.

**The approach.** Three moves, all of which you should be able to justify from first
principles. First, raise effective resolution where it matters: tile the frame and run
detection per tile, which trades compute for small-object recall, or use a
high-resolution narrow field-of-view sensor cued by a wide one. Second, use time. A
drone at range is a few pixels that move coherently against a background that does not,
so a temporal stack of registered frames turns an appearance problem into a motion
problem, which is where the signal actually is. Third, suppress the specific confusers
you have, which are birds, cloud edges, lens artefacts and insects near the lens, by
mining them as hard negatives instead of hoping a general detector handles them. The
architectures are in [Detection](../part04-vision/04-detection.md), the temporal
machinery in [Occupancy and temporal models](../part11-perception-autonomy/05-occupancy-temporal.md),
and the small-object evaluation discipline in
[Evaluation](../part13-retrieval-eval-reliability/02-evaluation.md).

**The trade-off.** Tiling multiplies inference cost by the tile count and raises false
positives, since every tile gets its own chance to be wrong; it buys recall that is
otherwise unavailable. A cued two-sensor design keeps compute low and introduces a
hand-off that can lose the target. Motion-first detection buys enormous sensitivity on
small moving objects and makes you vulnerable to platform motion and to anything else
that moves, which is why registration quality becomes the thing that decides whether the
approach works at all.

!!! tip "How to say it in the interview"
    "At a kilometre a small drone is a couple of pixels, so I would not start from a
    detector architecture, I would start from pixels on target and work out whether the
    sensor can see it at all. Once I know that, the signal is temporal: a coherent
    moving blob against a static background, so I'd register a short stack of frames and
    detect on the stack, with appearance used for classification after a track exists
    for detection. I would reject single-frame appearance detection as the
    primary path at range, since the object does not have enough pixels to have an
    appearance. The cost is that everything now depends on registration, so I'd monitor
    residual background flow as a health signal and I'd evaluate recall against range
    bands, never as one number, with birds and cloud edges as named slices in the
    false-positive report."

### 3.2 Track before you classify: the association problem is the system

**The problem.** A detection is an instantaneous guess. The decision the system makes is
about an object that persists, so the real output is a track: an identity, a state, a
velocity, an uncertainty, maintained through missed detections and across sensors that
each see part of the picture.

**The approach.** The classical pipeline is still the right starting point and the right
answer in an interview: predict with a motion model, associate detections to tracks by a
cost built from predicted position and appearance, update with a filter, manage track
birth and death with confirmation logic. The reason to prefer it here is that its failure
modes are inspectable, which matters when a human has to stay accountable for the
engagement. The mathematics is in [Tracking](../part11-perception-autonomy/04-tracking.md),
and multi-sensor fusion in [Sensor fusion](../part11-perception-autonomy/03-sensor-fusion.md).
Distributed fusion across platforms adds problems a single-platform tracker does not
have: clock skew between sensors, differing latencies, and the risk of double-counting
the same object reported by two systems, which is the specific thing "distributed
tracking across sensors and systems" has to solve.

**The trade-off.** A learned end-to-end tracker can beat a filter on benchmark
association, and it gives you less to inspect when a track is wrong, which is a poor
trade in a system that sequences engagements. Classical tracking gives calibrated
uncertainty and a tunable confirmation policy, and it requires you to hand-engineer the
motion model and the association cost.

!!! tip "How to say it in the interview"
    "I'd keep the tracker classical and put the learning in the detector and the
    classifier. The argument is accountability: a Kalman track has a covariance I can
    threshold on, and a confirmation policy I can state as a rule, which is what you need
    when a human is responsible for what happens next. The hard part at your scale is not
    the single-platform filter, it is fusing tracks from several systems, and there the
    failure I would design against first is duplicate tracks on one object, since that
    directly corrupts engagement sequencing. Concretely I'd fuse in a common frame with
    explicit per-sensor time offsets, use a gating test in state space that accounts for
    each sensor's covariance, and carry provenance on every fused track so an operator
    can see which sensors contributed."

### 3.3 Closing the loop on the airframe: SWaP as the architecture

**The problem.** An interceptor has to act on what it sees within its own control loop.
That removes the cloud, caps compute by mass and power, and makes the relevant latency
budget the one that keeps a controller stable rather than the one that keeps a user
happy.

**The approach.** Fix the power envelope first and derive the model from it. The
techniques that buy accuracy per watt are the ones in
[Quantization](../part06-llm-training/05-quantization.md) and
[Inference systems](../part14-systems/03-inference-systems.md): integer inference,
operator fusion, resolution scheduling, and running the expensive stage only when a
cheap stage says to. The discipline that keeps it honest is measuring end-to-end latency
as a distribution and designing for the tail, because a controller is destabilised by
the worst case rather than the mean.

**The trade-off.** On-board inference buys independence from the network and bounded
latency, and it costs model capacity, which usually shows up as reduced range or
increased false positives. Offloading to the tower buys capacity and makes the system
dependent on a link that an adversary is actively trying to break.

!!! tip "How to say it in the interview"
    "I'd treat watts as the spec and pick the model to fit, which usually means integer
    quantisation, a cheap always-on stage and an expensive gated one. The number I'd hold
    myself to is tail latency, not average, because the consumer of this output is a
    controller and the controller is destabilised by the 99th percentile. So I'd budget
    the loop explicitly, sensor to decision to actuation, measure it on the real hardware
    under thermal load rather than on a bench at room temperature, and treat a budget
    violation as a bug of the same severity as a wrong detection."

### 3.4 Evaluating a system whose real events almost never happen

**The problem.** You cannot assemble a representative dataset of intercepts. Real
engagements are rare and expensive, and the cases you care most about are the ones you
have the least data for.

**The approach.** Build the evaluation as a ladder and say which rung each claim comes
from. Unit and replay tests on recorded sensor data, which measures perception in
isolation. Simulation for the closed loop, which measures policy behaviour across
scenarios you can parameterise, with the known weakness that your simulator's sensor
model is wrong in ways that matter. Hardware-in-the-loop, which puts the real compute and
real timing into the loop with synthetic inputs. Then field tests and range events, which
are the only rung that measures the real thing and gives you the fewest samples. The
sim-to-real discipline is in [World models](../part11-perception-autonomy/07-world-models.md)
and the general framework in [Evaluation](../part13-retrieval-eval-reliability/02-evaluation.md).

**The trade-off.** Leaning on simulation buys coverage of rare scenarios and risks
optimising against your own sensor model; leaning on field data buys realism at a sample
size too small to support statistical claims. The useful stance is to say which rung a
number came from every time you quote one, and to track the gap between rungs as its own
metric.

!!! tip "How to say it in the interview"
    "I'd state every performance claim with the rung it came from, because the honest
    summary of this domain is that the realistic tests are tiny and the large tests are
    synthetic. Replay for perception, simulation for the closed loop, hardware in the
    loop for timing, range events for truth. The metric I'd add that teams often skip is
    the gap itself: for the handful of scenarios I can run on every rung, how far does
    simulation disagree with the range, and is that gap growing as the model changes. If
    I cannot show that gap, I cannot defend a simulation result to anyone whose
    responsibility is the real engagement."

## 4. ML system design: perception for counter-UAS

There is no design block on your schedule, and the two-interviewer block is where this
will arrive anyway. The prompt writes itself from the public record, since the Army
coverage describes Lattice detecting, tracking and intercepting UAS.

**The prompt.** "Design the perception system for a fixed site that has to detect small
drones, track them, and hand a confirmed track to an interceptor."

### Clarify and scope

* **What range matters?** Everything follows from this, because range sets pixels on
  target and therefore the sensor. Assume detection wanted by 2 km, confirmation by 1 km.
* **What is the site?** A 360-degree perimeter, or a sector. A full circle at useful
  resolution is many sensors, so ask.
* **What is the false-alarm budget?** Assume under one per hour per site, because an
  operator is the consumer.
* **Who decides to engage?** Assume a human authorises and the system proposes, which
  makes evidence presentation part of perception.
* **What is on-board versus on the tower?** Say that you will design the boundary rather
  than assume it.

### Metrics

| Layer | Metric | Why this one |
|---|---|---|
| Detection | Recall by range band and target size | One recall number hides the only thing that matters, which is how far out you see |
| Detection | False alarms per hour, by confuser class | Birds and cloud edges are different problems with different fixes |
| Tracking | Track continuity, identity switches, time to confirm | The decision consumes tracks, not detections |
| Fusion | Duplicate-track rate | A duplicate corrupts engagement sequencing directly |
| System | Sensor-to-decision latency, p99 | The consumer is a controller, destabilised by the tail |

### Back-of-envelope

* A 0.5 m target at 2 km subtends 0.25 mrad. A sensor with a 20-degree horizontal field
  across 4,000 pixels gives about 0.087 mrad per pixel, so the target is roughly 3 pixels
  across. That is detectable with temporal evidence and not with single-frame appearance.
* 360-degree coverage at a 20-degree field needs 18 sensors per elevation band. At 4K and
  10 fps that is on the order of $1.5 \times 10^9$ pixels per second entering the system,
  which is the number that forces a cheap first stage.
* Tiling each frame into 16 tiles for small-object recall means 2,880 tile-inferences per
  second. Price that against the compute on the tower before you commit to it.

### Data and labels

Real intercepts are rare, so the data strategy is the design. Record continuously at the
sites you have and mine negatives from them, because your false positives are free and
abundant and they are exactly what limits the product. Positives come from controlled
flights, which you can plan: fly the envelope deliberately across ranges, aspects,
lighting and backgrounds, and treat that flight plan as a dataset specification.
Synthetic data covers geometry and range you cannot fly, with the known weakness that
your sensor model is wrong, so use it for pre-training and validate on real flights.

### Model

A cheap always-on stage over registered frame stacks that proposes moving blobs, then an
expensive classifier on the crops of proposals that survive a short track. Put the
learning in detection and classification, keep tracking classical, and state why: a
filter gives a covariance you can threshold and a confirmation policy you can write down,
which is what a human-authorised engagement needs. Classification improves with track
length, so make the class estimate a function of the track rather than of one crop, which
is also how you separate a bird from a multirotor using wingbeat and trajectory
smoothness.

### Serving and the boundary

Detection and tracking on the sensor platform, because the pixel rate cannot be moved and
the link cannot be trusted. Fused tracks to Lattice, which is where cross-sensor
association and sequencing belong, since only there do you see every sensor. Terminal
guidance on the interceptor, closed loop, because nothing else meets the latency. Every
fused track carries provenance so an operator can see which sensors contributed, which is
the difference between evidence and an assertion.

### Evaluation and rollout

The ladder from §3.4, stated per claim: replay for perception, simulation for the closed
loop, hardware-in-the-loop for timing, range events for truth. Add the gap metric, which
is the disagreement between rungs on the scenarios you can run on all of them. Roll out
by site cohort with the new model running beside the old one and the old one
authoritative, with automatic revert on a health signal, because you cannot reach the
hardware.

### Failure modes to raise before you are asked

* Registration failure in wind, which turns a motion detector into a false-alarm
  generator. Monitor residual background flow as a health signal.
* Correlated failure across sensors in fog or low sun angle, where redundancy buys
  nothing because all sensors degrade together.
* Duplicate tracks on one object across systems, which is the specific thing distributed
  tracking has to solve and the thing that most damages sequencing.
* Operator trust, which false alarms destroy long before a miss does, since a miss is
  usually invisible to them.

!!! tip "How to open this design in the room"
    "I'd start with pixels on target, because that decides whether there is a problem at
    all. A half-metre target at two kilometres is a few pixels for a realistic sensor, so
    detection has to come from motion across registered frames, and appearance only earns
    its place once a track exists. That ordering sets everything else: a cheap always-on
    stage on the platform, an expensive classifier on surviving tracks, classical
    tracking so the confirmation policy is something a human can be accountable for, and
    fusion in Lattice because that is the only place that sees every sensor. I want to be
    clear that I am reasoning from the constraints rather than from your architecture, and
    I'd be interested in where you actually drew the on-board boundary."

## 5. Likely interview questions

!!! interview "Q1. Design a counter-UAS perception system for a fixed tower. Walk me through detect, track, classify."
    **Answer sketch.** Pixels on target first, which sets sensor and field-of-view
    choices. Wide sensor for search, narrow cued sensor for confirmation, or tiling with
    an explicit compute cost. Temporal stacking for detection; classical tracker for
    persistence; appearance classification only after a track exists. Named confuser
    slices. Range-banded recall and a false-alarm rate per hour as the headline metrics.
    Links: [Detection](../part04-vision/04-detection.md),
    [Tracking](../part11-perception-autonomy/04-tracking.md),
    [AV perception design](../part17-ml-system-design/05-perception-system-av.md).

    !!! tip "How to say it in the interview"
        "I'd design backwards from the decision. The decision needs a confirmed track
        with a classification, so detection only has to be sensitive enough to start a
        track, and that lets me put detection on motion over a registered frame stack
        instead of on single-frame appearance. The headline metric I'd commit to is
        false alarms per hour at a fixed range-banded recall, because an operator's trust
        is destroyed by false alarms long before it is destroyed by a miss they never
        learn about. I'd reject a single fixed wide-field sensor doing everything; it
        cannot buy pixels at range."

!!! interview "Q2. Your interceptor has 15 W for perception. How does that change your model?"
    **Answer sketch.** Derive from the budget: integer quantisation, a small backbone at
    reduced resolution, cheap gate plus gated expensive stage, operator fusion, tail
    latency as the metric, thermal testing. Say what accuracy you give up and how you
    measure it. Links: [Quantization](../part06-llm-training/05-quantization.md),
    [roofline](../part14-systems/04-hardware-memory-roofline.md).

!!! interview "Q3. Two sensors report what might be the same drone. How do you avoid a duplicate track?"
    **Answer sketch.** Common frame, per-sensor time offsets, state-space gating that
    uses each sensor's covariance, provenance on fused tracks, and a decision about
    whether fusion happens on detections or on tracks. Name the failure in both
    directions: duplicates corrupt engagement sequencing, over-merging loses a real
    second target. Links: [Sensor fusion](../part11-perception-autonomy/03-sensor-fusion.md).

!!! interview "Q4. There is no network. What breaks in a normally cloud-backed ML system?"
    **Answer sketch.** Model updates, telemetry, central fusion, time sync and any
    cloud inference. The redesign: everything in the decision loop on-board, store and
    forward for telemetry, local time discipline, deterministic behaviour under
    partition, and model updates as physically delivered signed artefacts. Links:
    [inference systems](../part14-systems/03-inference-systems.md),
    [ML platform and monitoring](../part17-ml-system-design/12-ml-platform-feature-store-monitoring.md).

!!! interview "Q5. How do you know your detector works, when you have 40 real engagements?"
    **Answer sketch.** The evaluation ladder from §3.4, the gap metric between rungs, and
    the statistical honesty of saying what 40 samples can and cannot support. Offer the
    alternative that does scale: synthetic and replay volume for perception, with field
    events reserved for validating the gap. Links:
    [evaluation](../part13-retrieval-eval-reliability/02-evaluation.md),
    [uncertainty](../part13-retrieval-eval-reliability/03-uncertainty-reliability.md).

!!! interview "Q6. GPS is denied. How does the platform know where it is?"
    **Answer sketch.** Visual-inertial odometry for relative motion, with drift that
    grows without bound; map-based or terrain-based absolute fixes where a prior exists;
    tight IMU coupling for the short term. The honest framing: relative is solvable,
    absolute needs a prior, and the prior is the hard part. Links:
    [geometry](../part04-vision/06-geometry.md), [3D perception](../part04-vision/07-3d-perception.md),
    and [Part XXI's frames chapter](../part21-zipline-offboard/01-frames-and-camera-geometry.md).

!!! interview "Q7. A classifier calls a bird a drone once an hour. How do you fix it?"
    **Answer sketch.** Measure before changing: is the track real and the class wrong, or
    is the track spurious. Mine the confusions from field recordings as hard negatives,
    add wingbeat-frequency or trajectory-smoothness features that separate birds from
    multirotors over time, and move the decision later in the pipeline where more
    temporal evidence exists. Then set the operating point from the cost of each error.

!!! interview "Q8. How would you ship a model update to deployed hardware you cannot reach?"
    **Answer sketch.** Signed artefacts, staged rollout by platform cohort, the ability
    to run new and old models side by side with the old one authoritative, an automatic
    revert on a health signal, and an offline validation suite that runs on the device
    before the new model is allowed to be authoritative. This is the question your
    background answers best.

!!! interview "Q9. When should a human be in the loop, and where would you put the boundary?"
    **Answer sketch.** Treat it as an interface question: the system proposes, the human
    authorises, and the proposal has to carry enough evidence to be authorised quickly.
    That means tracks with provenance, calibrated confidence and a clear statement of what
    the system is uncertain about. Be direct that you consider this a design requirement
    rather than a policy afterthought, and do not overclaim knowledge of their actual
    authority model.

!!! interview "Q10. Tell me about a system you shipped that could fail in the field."
    **Answer sketch.** This is the bar-raiser block. Pick the story with a real
    consequence, state the decision you made with incomplete information, and say what
    you measured afterwards to find out whether you were right. Links:
    [project deep dive](../part20-project-deep-dive/index.md).

## 6. Questions to ask them

Lunch and the walkout are evaluated, and good questions here are the cheapest signal you
can buy. Ones that only work if you have thought about the problem:

* How much of the detect-to-intercept loop runs on the airframe today, and what forced
  that boundary?
* How do you decide what goes into simulation versus what has to be proven on a range?
* When perception and the operator disagree, what does the system do?
* What is the thing that breaks first when the network degrades in the field?
* How does a model update actually reach deployed hardware, and how long does that take?

## 7. What to bring from your background

| Anduril problem | What you have | How to connect it |
|---|---|---|
| Small-object detection at range | Large-scale detection on real imagery | Talk about recall at small object sizes and the slices where it collapsed, and about mining hard negatives from production instead of from a benchmark. |
| Models on devices you cannot reach | Edge perception shipped to a fleet | Staged rollout, shadow comparison and automatic revert. This is the most transferable thing you own. |
| Evaluation with scarce ground truth | Recall floors defended to stakeholders | Describe how you defended a threshold when the test set was smaller than the decision deserved, and what you did to make the claim honest anyway. |
| Tracking and association | Perception pipelines with temporal state | Bring the failure modes: identity switches, duplicate tracks, and what you monitored to catch them. |
| Field constraints | Production ownership under latency budgets | Tail latency as a spec, measured on real hardware under load. |

One habit to carry into every block: when you do not know how Anduril does something,
say that you are reasoning from the constraints, draw what the constraints imply, and
ask what they actually chose. In a company that publishes nothing, that is the behaviour
that separates a staff candidate from someone who read a press release.

## 8. Sources

**Press and trade coverage (the bulk of the public record)**

* "US Army selects Anduril's computer-vision-based Lattice platform for counter-UAS". [imveurope.com](https://www.imveurope.com/article/us-army-selects-andurils-computer-vision-based-lattice-platform-counter-uas)
* "Anduril Lattice and the US Army UAS programme", describing autonomy-enhanced fire control, distributed tracking across sensors and systems, and engagement sequence optimisation. [army-technology.com](https://www.army-technology.com/news/anduril-lattice-us-army-uas/)
* "Anduril unveils software to manage hordes of drones" (Defense News, May 2023). [defensenews.com](https://www.defensenews.com/industry/2023/05/03/anduril-unveils-software-to-manage-hordes-of-drones/)
* "Anduril Lattice selected by the US Army" (Next Gen Defense). [nextgendefense.com](https://nextgendefense.com/anduril-lattice-us-army/)
* "AI for security: autonomous surveillance at a Marine base has warzone potential" (Defense News). [defensenews.com](https://www.defensenews.com/?p=25366)

**Engineer interviews**

* Software Engineering Daily 1123, interview with an Anduril engineer on counter-UAS, the interceptor and sentry tower working together in real time. [transcript PDF](https://softwareengineeringdaily.com/wp-content/uploads/2020/08/SED1123-Anduril.pdf)
* Software Engineering Daily 1381, with Anduril's Head of Perception on Lattice. [transcript PDF](https://softwareengineeringdaily.com/wp-content/uploads/2021/11/SED1381-Forrest-Landola.pdf) (the available transcript is substantially garbled, so treat it as a pointer rather than a quotable source)

**Role descriptions (team shape, not technical claims)**

* Senior Software Engineer, Perception: visual perception, SLAM, motion planning, controls, state estimation. [job-boards.greenhouse.io/andurilindustries/jobs/5124926007](https://job-boards.greenhouse.io/andurilindustries/jobs/5124926007)
* Senior Software Engineer, Perception (second posting). [job-boards.greenhouse.io/andurilindustries/jobs/4775819007](https://job-boards.greenhouse.io/andurilindustries/jobs/4775819007)
* Software Engineer, Perception: integrating machine learning and computer vision algorithms into Lattice. [job-boards.greenhouse.io/andurilindustries/jobs/4700427007](https://job-boards.greenhouse.io/andurilindustries/jobs/4700427007)
* Computer Vision Engineer, Space. [job-boards.greenhouse.io/andurilindustries/jobs/5016334007](https://job-boards.greenhouse.io/andurilindustries/jobs/5016334007)
* Force Protection team page. [builtin.com/company/anduril/teams/force-protection](https://builtin.com/company/anduril/teams/force-protection)

**A note on these sources.** There is no Anduril research page, dataset or engineering
blog to cite. Everything technical in this chapter is either attributed to the press and
interview sources above or derived from the physics and the constraints and labelled as
inference. A third-party book on the Anduril stack exists on Leanpub; it is not an
Anduril publication and is not cited here.
