# Uber Maps Optimization

> **Why this matters at staff level.** Uber's maps stack is the clearest published example
> of a hybrid system: a physics-style routing engine that sums segment traversal times,
> with learned models bolted on at two specific seams. Uber wrote down why they chose
> those seams, which is unusual and makes this loop preparable. Strong signal is naming
> the seam, explaining why they did not rebuild routing, and reasoning about a hundred
> million road segments as a systems problem.

## TL;DR: the interview card

- **The role**: Sr Machine Learning Engineer, Maps Optimization. The round you have is
  labelled *Software Engineering: Coding + Design & Architecture*, which means graphs,
  streams and services carry at least as much weight as models.
- **The graph**: Uber's traffic post describes mapping GPS pings onto a global road
  graph of about 100 million segments, with pings arriving roughly every 4 seconds per
  trip ([blog](https://www.uber.com/blog/scaling-real-time-traffic/)).
- **The newer model, DeepETT**: a deep learning system that turns raw GPS signals from
  driver phones into segment-level speed predictions, forecasting travel time per
  segment every few minutes across several horizons, with a reported 6% improvement in
  long-trip arrival accuracy (same post).
- **The architectural decision to quote**: segment forecasts are fed to the routing
  engine, which sums them into an initial arrival estimate. Uber says it chose that
  boundary to avoid rebuilding routing (same post).
- **The older model, DeepETA**: a model that predicts the *residual* between the routing
  engine's ETA and the observed outcome, described as a hybrid of physics-based routing
  and deep learning and as the highest-QPS model at Uber
  ([blog](https://www.uber.com/blog/deepeta-how-uber-predicts-arrival-times/)).
- **Two learned seams, one engine**: speeds going in, residual coming out. Being able to
  say why both exist, and what each one can fix that the other cannot, is the core of
  this interview.
- **The traffic layer is shared**: it feeds pricing and navigation as well as ETAs, so a
  regression in segment speeds is not only a map problem.
- **Format notes**: HackerRank in the browser with a virtual whiteboard tab, Zoom with
  camera on, no outside AI tools permitted, pen and paper recommended as a backup.

## 0. Your loop, round by round

| Block | With | What it grades | Prepare with |
|---|---|---|---|
| **Coding plus Design & Architecture**, 60 minutes | Siva Natarajan, Software Engineering | One sitting that mixes implementation with system design. Expect a graph or streaming implementation, then a design discussion on top of it. | §3, §4, [coding canon](../part16-coding-canon/index.md), [ETA forecasting](../part17-ml-system-design/10-forecasting-eta.md) |

A 60-minute block with both halves in it is a time-management test. Budget it out loud:
ten minutes to agree on the problem and the interface, twenty-five to write code that
runs, five to test it, and the rest for the design conversation. Say that plan at the
start, because a candidate who runs out of time with no working code and no design
discussion fails a round they could have passed either way.

Two preparation notes specific to this format. The whiteboard lives in a tab of the
HackerRank IDE, so practise switching between code and diagram in one window. And since
the title says Software Engineering rather than Machine Learning, lead with correctness,
complexity and interfaces, then bring the model in when the design half starts.

!!! warning "Hiring context worth knowing"
    The recruiter on this role noted being out of office from 20 November to 6 December,
    so expect scheduling of any further rounds to resume in the second week of December.
    That gives you time to prepare the design half properly.

## 1. The business in one paragraph

Uber's maps organisation owns the road graph, the traffic estimates on it, the routes
drawn through it and the arrival times quoted from it. Those outputs are not internal:
an ETA sets a rider's expectation, a route sets a driver's earnings per hour, and the
traffic layer feeds pricing. That is why the published architecture is conservative. A
deterministic routing engine remains the backbone, because it is inspectable and because
pricing and navigation depend on it, and machine learning is inserted at seams where it
demonstrably helps without making the whole system opaque. Uber's engineering blog is
genuinely good on this subject and names the trade-offs directly, which makes it the
primary preparation material.

## The ML problems that define the team

| Problem | Why it is hard | Public evidence |
|---|---|---|
| **Map matching noisy GPS to a road graph** | Urban pings are metres off, roads run parallel and stacked, and a ping every 4 seconds at speed leaves large gaps between fixes. | Traffic post: pings roughly every 4 seconds mapped onto a graph of about 100 million segments ([blog](https://www.uber.com/blog/scaling-real-time-traffic/)). |
| **Estimating current speed on every segment** | Most segments have little or no traffic at any instant, so the estimate has to borrow strength across space and time. | Same post: segment-level speed predictions from raw GPS, handling sparse roads. |
| **Forecasting segment travel time over horizons** | A long trip traverses segments you will reach in 40 minutes, so you need forecasts, not nowcasts. | Same post: forecasts every few minutes across several horizons; reported 6% gain on long-trip accuracy. |
| **Correcting the routing engine's ETA** | The sum of segment times misses pickup behaviour, intersections, local effects and systematic bias. | DeepETA post: predicting the residual between routing ETA and observed outcome ([blog](https://www.uber.com/blog/deepeta-how-uber-predicts-arrival-times/)). |
| **Serving it at Uber's request rate** | ETAs are requested constantly, by riders, drivers, pricing and dispatch. | DeepETA post describes the model as the highest-QPS model at Uber. |
| **Keeping a shared layer safe to change** | Traffic feeds navigation and pricing, so a model regression propagates. | Traffic post notes the traffic layer also feeds pricing and navigation. |

## 2. The stack as publicly described

```mermaid
flowchart LR
  A["Driver phone GPS<br/>ping every ~4 s"] --> B["Map matching:<br/>ping to road segment"]
  B --> C["Segment speed<br/>observations (sparse)"]
  C --> D["DeepETT:<br/>segment speed / travel-time<br/>forecasts, several horizons"]
  D --> E["Routing engine:<br/>shortest path, sums<br/>segment traversal times"]
  E --> F["Initial ETA"]
  F --> G["DeepETA:<br/>predicts residual<br/>(routing ETA vs observed)"]
  G --> H["Served ETA"]
  D --> I["Pricing"]
  D --> J["Navigation"]
```

**Known from the posts**: pings arrive roughly every 4 seconds and are matched to a graph
of about 100 million segments; a deep model produces segment-level speed and travel-time
forecasts across horizons; those forecasts feed the routing engine, which sums them;
Uber chose that boundary explicitly to avoid rebuilding routing; a separate model
predicts the residual between routing ETA and the observed outcome and is the
highest-QPS model at the company; the traffic layer also serves pricing and navigation.

**Not described publicly**: the map-matching algorithm, the DeepETT architecture, the
feature set, and how the two learned stages are trained relative to each other. If you
are asked, reason from the constraints and say you are doing so.

## 3. Deep dives

### 3.1 Map matching: the problem everyone underestimates

**The problem.** A GPS fix is a noisy point; the thing you need is a path. In a city the
noise is comparable to the distance between parallel roads, an elevated road sits on top
of a surface street, and at 60 km/h a 4-second gap is 67 metres of unobserved travel. A
greedy nearest-segment assignment produces paths that teleport between roads and
destroys the speed estimates computed from them.

**The approach.** Treat it as inference over a sequence. The standard formulation is a
hidden Markov model whose hidden states are candidate segments for each ping, with an
emission term from the ping-to-segment distance and a transition term from the network
distance between candidates compared with the straight-line distance travelled, decoded
with Viterbi. That gives a globally consistent path instead of a locally plausible one.
The machinery is the same dynamic programming you already know from
[sequence models](../part05-sequence-transformers/index.md), and the graph search in the
transition term is the shortest-path problem from §3.2.

**The trade-off.** HMM matching buys topological consistency and robustness to a single
bad fix, at the cost of latency, since a globally optimal decode wants future pings, and
of compute per trip. The online compromise is a windowed decode: commit the path up to
a few pings back and keep the last window open. That is the decision an interviewer is
likely probing, because it is where correctness meets product latency.

!!! tip "How to say it in the interview"
    "I'd decode the path rather than assign each ping, because at 4-second intervals the
    ping-to-road distance alone cannot distinguish a frontage road from the highway next
    to it. So: candidate segments per ping, emission cost from distance, transition cost
    comparing network distance against distance travelled, Viterbi over the sequence.
    Online, I'd keep a sliding window and only commit pings older than the window, which
    is where I'd expect the interesting argument, since committing late is more accurate
    and committing early is what navigation needs. I'd measure it against hand-labelled
    trips on the slices that break matchers: parallel roads, overpasses, tunnels with no
    fix at all, and the first pings of a trip in a parking structure."

### 3.2 A hundred million segments: routing as a systems problem

**The problem.** Dijkstra on a continental road graph is far too slow to serve
interactively, and the graph's edge weights change every few minutes as new traffic
forecasts land.

**The approach.** The textbook ladder: Dijkstra, then A\* with a geometric heuristic,
then preprocessing-based speedups (contraction hierarchies, hub labels, transit nodes)
that answer queries in microseconds after building an index. The complication Uber has is
that preprocessing assumes static weights, and the whole point of the traffic layer is
that weights change. The usual resolution is a hierarchy that is topologically static with
dynamically reweighted upper levels, plus partitioning the graph into tiles so a weight
update only invalidates the tiles it touches. State that the dynamic-weight constraint is
what makes the choice interesting; it is the part candidates miss.

**The trade-off.** Heavy preprocessing buys query latency and costs update freshness and
index rebuild time. Plain A\* buys immediate responsiveness to new weights and costs
query latency at continental scale. Where the system sits on that line should be decided
by how fast weights actually move, which is every few minutes per the traffic post, not
every second.

!!! tip "How to say it in the interview"
    "The thing that decides the routing architecture is not the graph size, it is how
    often the weights change. Your traffic post says forecasts refresh every few minutes,
    which is slow enough that I would still preprocess, but I'd keep the preprocessing
    separated into a static topology layer and a dynamic weight layer, and partition into
    tiles so a forecast update invalidates a bounded set of tiles instead of the index.
    I'd reject full contraction-hierarchy rebuilds on every forecast cycle on cost, and
    I'd reject plain A\* at this scale on latency. The number I'd want before committing
    is the fraction of segments whose forecast actually changes materially per cycle,
    because if it is small the invalidation story is easy and if it is large the whole
    design changes."

### 3.3 Why the learned speeds go in and the learned correction comes out

**The problem.** There are two distinct errors in an ETA. The first is that you do not
know how fast each road currently is, which is an input problem. The second is that even
with perfect segment speeds, the sum of segment traversal times is not the trip duration,
because of pickup, parking, intersections, turn penalties and systematic local effects.
One model cannot cleanly fix both.

**The approach.** Uber's published architecture puts a model on each side of the engine.
DeepETT predicts segment speeds and travel times across horizons and hands them to the
routing engine, which sums them. DeepETA then predicts the residual between that sum and
what actually happened. Uber describes choosing the forecast-to-routing boundary
specifically to avoid rebuilding routing, and describes DeepETA as a hybrid of
physics-based routing and deep learning. The residual framing is worth understanding
precisely: learning a correction to a strong baseline is easier than learning the whole
function, because the baseline already carries the graph, the distance and the topology,
so the model only has to learn what the baseline systematically gets wrong. The general
treatment is in [Forecasting and ETA](../part17-ml-system-design/10-forecasting-eta.md).

**The trade-off.** Residual learning on top of a deterministic engine keeps the system
inspectable, lets pricing and navigation keep using the engine's output, and bounds how
wrong the learned part can make things. It gives up the accuracy a fully learned
end-to-end model might reach, and it creates a coupling problem: improve segment
forecasts and you shift the residual distribution the correction model was trained on, so
the two stages have to be retrained and evaluated with that interaction in mind.

!!! production "Uber: DeepETA and DeepETT"
    Uber reports a deep model producing segment-level speed and travel-time forecasts
    every few minutes across several horizons, feeding a routing engine that sums segment
    times, with a reported 6% improvement in long-trip arrival accuracy; and a separate
    post-processing model that predicts the residual between the routing engine's ETA and
    the observed outcome, described as the highest-QPS model at Uber. Figures are
    company-reported.
    Sources: ["Scaling real-time traffic"](https://www.uber.com/blog/scaling-real-time-traffic/),
    ["DeepETA: how Uber predicts arrival times"](https://www.uber.com/blog/deepeta-how-uber-predicts-arrival-times/).

!!! tip "How to say it in the interview"
    "I'd keep the engine and learn on both sides of it, which is what your stack does,
    and I'd be able to say why each side exists. Segment forecasts fix the input error,
    the residual model fixes the structural error that no segment speed can express,
    like pickup time and turn costs. Keeping the deterministic engine in the middle is
    what lets pricing and navigation share the traffic layer, and it bounds the damage a
    bad model can do. The coupling is the part I'd plan for: when segment forecasts
    improve, the residual's target distribution shifts, so I'd retrain them as a pair and
    evaluate end to end on held-out trips, not separately on their own losses."

### 3.4 Estimating speed on roads nobody is driving

**The problem.** At any instant, the overwhelming majority of a hundred million segments
have no vehicle on them. Uber's post says the model handles sparse roads, which is the
polite name for the hard half of the problem.

**The approach.** Borrow strength along three axes. Spatially, from adjacent and
similar segments, which is what a graph neural network or a spatial smoothing prior
buys you. Temporally, from the same segment at the same time last week, which captures
the strong weekly periodicity of traffic. And by road attributes: speed limit, class,
lane count, which let the model fall back on a prior when there is no observation at
all. The honest framing is a hierarchy of fallbacks with an uncertainty attached to each
level, so a downstream consumer can tell the difference between a measured 12 km/h and a
guessed 12 km/h.

**The trade-off.** Aggressive spatial smoothing fills in the map and blurs genuine local
differences, including the ones that matter most, like a single blocked street. Strict
reliance on observations keeps the estimates honest and leaves most of the graph with no
estimate. The resolution is to propagate uncertainty rather than to pick, and to let the
router treat a high-variance segment differently from a low-variance one.

!!! tip "How to say it in the interview"
    "Sparsity is the main event: most segments have no observation this minute, so the
    model is mostly interpolation and the question is what it interpolates from. I'd use
    the same segment last week for periodicity, the neighbourhood for spatial
    correlation, and road attributes as the prior when there is nothing else. The thing I
    would insist on is that each estimate carries a variance, because the router and the
    pricing system should be allowed to behave differently when the speed is a guess. For
    evaluation I'd slice by observation density, since a model that looks good on average
    is usually just good on busy roads, and the trips that make riders angry are on the
    quiet ones."

### 3.5 Serving the highest-QPS model at the company

**The problem.** Every rider screen, every dispatch decision and every price needs an
ETA. Uber describes DeepETA as the highest-QPS model at the company, which makes
inference latency a product constraint and model size a cost constraint.

**The approach.** The levers are the standard ones from
[Inference systems](../part14-systems/03-inference-systems.md): keep the model small
enough that the forward pass is not the bottleneck, precompute and cache everything that
does not depend on the request, make the feature fetch the thing you optimise rather than
the matrix multiply, and batch at the serving layer. At this request rate the feature
store is usually the constraint, which is the content of
[ML platform, feature store and monitoring](../part17-ml-system-design/12-ml-platform-feature-store-monitoring.md).

**The trade-off.** A bigger model buys accuracy and costs latency and money at every
request, multiplied by a volume that makes small per-request costs into large bills. A
cached or precomputed design buys latency and introduces staleness, which for ETAs means
quoting a number computed before the traffic changed.

!!! tip "How to say it in the interview"
    "At the highest QPS in the company, I'd expect the feature fetch to dominate the
    forward pass, so that is what I'd profile first instead of optimising the model. The
    design I'd defend is a small model with aggressive precomputation of everything
    request-independent, and a hard p99 budget that the model is chosen to fit. The
    staleness this buys has to be bounded explicitly: an ETA computed against traffic
    from ten minutes ago is a product bug even if the service was fast, so I'd track the
    age of the traffic snapshot behind every served ETA as a first-class metric."

## 4. ML system design: the ETA system end to end

Your round is labelled Coding plus Design and Architecture, which is a software design
round. Prepare the ML version too, because the role is Sr MLE and the design half can go
either way.

**The prompt.** "Design the system that produces the arrival time a rider sees."

### Clarify and scope

* **Which ETA?** Time to pickup and time to destination are different problems with
  different features, and pickup is where the structural error lives. Ask, then say you
  will design the trip ETA and note where pickup differs.
* **What is the accuracy target, and in what units?** Mean error is the wrong unit;
  propose the fraction of trips within a tolerance, since that is what a rider feels.
* **Who else consumes it?** The traffic post says pricing and navigation share the layer,
  which constrains how freely you can change it.
* **What latency?** The DeepETA post calls it the highest-QPS model at Uber, so assume a
  tight p99 and a cost per request that matters at volume.

### Metrics

| Layer | Metric | Why this one |
|---|---|---|
| Segment model | Horizon-aware travel-time error per segment | A 5-minute and a 40-minute forecast are different models' problems |
| Segment model | Error sliced by observation density | A good average usually means good on busy roads only |
| Trip | Fraction of trips within tolerance, by trip length | The rider experiences the trip, not the segment |
| Trip | Signed bias by city and hour | Systematic lateness is a different failure from noise |
| Serving | p99 latency and age of the traffic snapshot behind each ETA | A fast stale answer is still a product bug |

### Back-of-envelope

* Pings arrive roughly every 4 seconds per trip. Assume 1 million concurrent trips at
  peak: 250,000 pings per second to match and aggregate.
* The graph has about 100 million segments. Refreshing a forecast for every segment every
  5 minutes is 333,000 segment-forecasts per second, which is why you forecast where
  observations and demand are and fall back on priors elsewhere.
* If every rider screen refreshes an ETA every 10 seconds, a million concurrent riders is
  100,000 ETA requests per second before dispatch and pricing are counted. Assumptions,
  stated as such, but they are the right order of magnitude to design against.

### Data and labels

The label is free and delayed: every completed trip is a supervised example of its own
duration, and every traversed segment is an example of that segment's travel time. That
abundance hides two traps. Selection bias, because you only observe speeds on roads
drivers were routed onto, and the router's choices are a function of your own previous
forecasts, which is a feedback loop worth naming out loud. And censoring, because trips
that were cancelled after a long wait are the worst ETAs you have and they are missing
from the completed-trip table.

### Model

Follow the published shape and be able to justify it: a learned segment forecaster whose
output feeds the deterministic routing engine, and a learned residual model on the
engine's output. Features for the segment model: the same segment at the same hour last
week for periodicity, the neighbourhood for spatial correlation, road attributes as the
prior, and recent observations where they exist. Features for the residual: route
geometry, turn count, time of day, origin and destination cell, and the pickup context
that no segment speed can express.

### Serving

Precompute everything request-independent. Segment forecasts land in a geographically
partitioned store on a few-minute cadence; the router reads them; the residual model runs
per request on a small feature vector. At this request rate, profile the feature fetch
before the forward pass, because the fetch is usually the constraint. Carry the traffic
snapshot age through to the response so staleness is measurable rather than invisible.

### Evaluation and experimentation

Offline, horizon-aware and density-sliced error against the two honest baselines, which
are last week's same hour and current speed held constant. Online, an experiment on the
rider-facing metric, which is the fraction of trips within tolerance plus cancellation
rate, not forecast loss. Because the layer is shared, shadow the forecast and measure
downstream effects on routes and prices before shipping, and stage by city.

### Failure modes to raise before you are asked

* The feedback loop: forecasts shape routes, routes shape observations, observations
  shape forecasts. Mitigate with deliberate exploration or by weighting observations by
  how much the router's choice was forced.
* Stage coupling: improving segment forecasts shifts the residual model's target
  distribution, so the two have to be retrained and evaluated as a pair.
* Recurring events that look like model error, which are a calendar feature rather than a
  training problem.
* Sparse-road quality, which is invisible in aggregate metrics and highly visible to the
  rider on a quiet street.

!!! tip "How to open this design in the room"
    "I'd keep the routing engine in the middle and learn on both sides of it, which is
    the architecture your blog describes, and the reason I'd defend it is that routing is
    a shared dependency for pricing and navigation as well as a strong prior that already
    encodes distance and topology. So: a segment forecaster feeding the engine, a residual
    model correcting its output. The metric I'd commit to is the fraction of trips within
    tolerance by trip length, not mean error, and I'd slice segment error by observation
    density, because most of a hundred million segments have no observation this minute
    and that is where the quality actually lives. The risk I'd flag early is the feedback
    loop: our forecasts choose the routes that generate our observations."

## 5. Likely interview questions

!!! interview "Q1. Implement map matching: given a sequence of GPS pings and a road graph, return the path driven."
    **Answer sketch.** Candidate segments per ping by spatial index; emission cost from
    perpendicular distance; transition cost comparing network distance between candidates
    with the distance implied by elapsed time; Viterbi over the lattice; windowed commit
    for the online case. Complexity in terms of pings times candidates squared, and what
    to do when a ping has no candidate at all.

    !!! tip "How to say it in the interview"
        "I'd set up the lattice first and say the costs out loud before coding: emission
        from distance, transition from network distance versus travelled distance. Then I
        write Viterbi, which is the part that is mechanical. The cases I'd test are a
        tunnel with a long gap, two parallel roads, and a ping that lands on no segment,
        where I'd rather carry a skip state than drop the ping, because dropping it
        silently corrupts the speed estimate downstream."

!!! interview "Q2. Design the service that keeps current speed estimates for 100 million segments fresh."
    **Answer sketch.** Ingest pings, match, aggregate per segment per time bucket, write
    to a store partitioned geographically, publish forecasts every few minutes to
    consumers. Discuss windowing, late data, idempotency on replay, hot partitions in
    dense cities, and what consumers do when an update is missing. Links:
    [ETA forecasting](../part17-ml-system-design/10-forecasting-eta.md),
    [ML platform](../part17-ml-system-design/12-ml-platform-feature-store-monitoring.md).

!!! interview "Q3. Why would you not train one end-to-end model that reads the route and outputs the ETA?"
    **Answer sketch.** The published reasons: routing is shared with pricing and
    navigation, the engine carries graph topology and distance for free, inspectability,
    and bounded damage from a model regression. The cost admitted honestly: a fully
    learned model might be more accurate. Then the hybrid argument, with the residual
    framing explained.

    !!! tip "How to say it in the interview"
        "Because the engine is a shared dependency and a strong prior at the same time.
        Your traffic post says the forecast-to-routing boundary was chosen to avoid
        rebuilding routing, and that is the right instinct for a layer that pricing and
        navigation also consume. Learning the residual against it is also a better
        learning problem: the baseline already encodes distance and topology, so the model
        only has to learn systematic error. What I'd give up is the ceiling, and I'd be
        willing to test that by training an end-to-end model offline purely as an upper
        bound, to know how much the architecture is costing me."

!!! interview "Q4. A city reports ETAs are 20% too low every Friday evening. How do you debug it?"
    **Answer sketch.** Localise the stage: segment speeds, routing, or residual. Compare
    predicted against actual segment traversal times for those hours to see whether the
    forecast or the correction is wrong. Check whether Friday evening is
    under-represented in training, whether the horizon is long enough that the forecast
    is extrapolating, and whether a recurring event is unmodelled. Then the fix ladder:
    reweight training data, add a horizon-aware feature, or add an explicit calendar
    feature, each with an evaluation on that slice.

!!! interview "Q5. Detect road closures from driver GPS traces."
    **Answer sketch.** Frame as a change-detection problem on a sparse signal: expected
    traversals from historical rates versus observed traversals, with the key difficulty
    being that an absence of data is not evidence of closure on a quiet road. Require
    attempts-and-diversions as positive evidence, which is far stronger than absence.
    Set the alerting threshold by the asymmetric cost: routing around an open road is
    cheap, routing into a closed one is expensive. Uber's posts do not cover closure
    detection, so say you are designing rather than recalling.

!!! interview "Q6. The traffic layer feeds pricing. How does that change your release process?"
    **Answer sketch.** A shared dependency means a model change is a cross-team change.
    Shadow the new forecast, compare downstream effects on routes, ETAs and prices, not
    just on forecast loss; stage by geography; have an explicit revert; and alert on the
    downstream metrics rather than only the model metrics.

!!! interview "Q7. How do you evaluate a travel-time forecast properly?"
    **Answer sketch.** Horizon-aware error, since a 5-minute and a 40-minute forecast are
    different problems; slices by observation density, road class, time of day and city;
    trip-level error, since that is what the rider feels; calibration of the uncertainty;
    and a comparison against the honest baselines, which are last week's same hour and
    the current measured speed held constant. Links:
    [evaluation](../part13-retrieval-eval-reliability/02-evaluation.md).

!!! interview "Q8. Design the shortest-path service. What do you precompute?"
    **Answer sketch.** From §3.2: static topology plus dynamic weights, tiled
    partitioning so updates invalidate bounded regions, A\* with landmarks where
    freshness matters most, and a cache keyed on origin and destination cells. Quantify
    the decision with the rate at which weights actually change.

!!! interview "Q9. You have 60 minutes and a design question bigger than that. What do you do?"
    **Answer sketch.** This is implicitly graded in every round of this shape. Say the
    plan, pick the component you will go deep on, name what you are deliberately leaving
    shallow, and come back to it if time allows. Managing scope out loud is the staff
    behaviour.

## 6. What to bring from your background

| Uber Maps problem | What you have | How to connect it |
|---|---|---|
| Hybrid learned plus deterministic systems | Perception stacks with classical and learned stages | The argument is the same: keep the inspectable stage, learn the residual, bound the damage. |
| Sparse supervision across a huge index | Detection over long-tailed real data | Slicing by density, carrying uncertainty, and refusing to report a single average number. |
| Streaming aggregation at scale | ML systems ownership | Late data, idempotent replay and hot partitions are the parts that separate experience from theory. |
| High-QPS serving | Production latency budgets | Profile the feature fetch before the model; defend a p99 budget. |
| Cross-team shared dependency | Shipping into systems other teams consume | Shadow comparison on downstream metrics, staged by region, with a revert. |

For the coding half, the two implementations worth having at your fingertips are Viterbi
over a lattice and Dijkstra or A\* with a priority queue. Both appear in the
[coding canon](../part16-coding-canon/index.md), and both are the kind of thing that is
easy when rehearsed and painful when derived live in a browser IDE.

## 7. Sources

**Uber engineering posts**

* "Scaling real-time traffic": segment-level speed prediction from raw GPS, forecasts every few minutes across horizons, about 100 million road segments, pings roughly every 4 seconds, reported 6% long-trip accuracy improvement, the forecast-to-routing boundary chosen to avoid rebuilding routing. [uber.com/blog/scaling-real-time-traffic](https://www.uber.com/blog/scaling-real-time-traffic/)
* "DeepETA: how Uber predicts arrival times using deep learning": residual prediction on top of the routing engine's ETA, described as a hybrid of physics-based routing and deep learning and as the highest-QPS model at Uber. [uber.com/blog/deepeta-how-uber-predicts-arrival-times](https://www.uber.com/blog/deepeta-how-uber-predicts-arrival-times/)

**Related chapters in this book**

* [Forecasting and ETA system design](../part17-ml-system-design/10-forecasting-eta.md)
* [ML platform, feature store and monitoring](../part17-ml-system-design/12-ml-platform-feature-store-monitoring.md)
* [Inference systems](../part14-systems/03-inference-systems.md)
* [Uber and DoorDash marketplace deep dive](../part18-company-deep-dives/uber-doordash.md), which covers the marketplace side of Uber rather than maps

**A note on these sources.** Map matching, road-closure detection and the DeepETT
architecture are not described in Uber's public posts. Where this chapter covers them it
is reasoning from the constraints the posts do state, and it says so in the text.
