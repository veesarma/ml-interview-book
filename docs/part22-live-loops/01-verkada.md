# Verkada

> **Why this matters at staff level.** Verkada sells cameras and a cloud platform as one
> product, which means every vision decision is decided by the unit economics of the
> camera, well before the accuracy table in a paper gets a vote. Their own engineering posts are
> unusually explicit about this: the first detection launch was shaped by the fact that
> running a detector per stream would have needed about one GPU per camera, and the
> newest search feature works because the expensive half of the model runs before anyone
> types a query. Strong signal in this loop is reasoning in watts, dollars per stream and
> milliseconds, and still naming the metric you would watch.

## TL;DR: the interview card

- **The bet**: hardware plus a hybrid cloud platform. Models run on the camera where the
  data is dense, and in the cloud where the data is sparse. Verkada says it builds and
  fine-tunes its own models for its cameras, frequently starting from open-source
  foundation models ([AI Advantage](https://docs.verkada.com/docs/verkada-ai-advantage.pdf)).
- **The founding constraint**: the 2018 people-and-vehicle-detection post reports that
  running a YOLOv3 detector continuously on every stream would have required roughly one
  GPU per camera, so the first version gated on the motion measurement the cameras
  already produced, and on-camera preprocessing later cut GPU load by about an order of
  magnitude ([blog](https://verkada.com/blog/surveillance-solution-feature-people-vehicle-detection)).
- **Edge inference, concretely**: the AF64 face-recognition post describes a camera built
  on an Ambarella CV75 running a dual inference pipeline, with SoC register and scheduler
  priority tuning to keep the network fed under load, and an iToF depth sensor that runs
  at a lower frame rate because its frames need heavy post-processing first
  ([blog](https://www.verkada.com/blog/inside-the-af64-how-verkada-unlocked-face-recognition/)).
- **Retrieval, not classification**: AI-powered search takes free-form text instead of
  predefined attribute filters, matching a CLIP text encoder's query embedding against
  embeddings computed ahead of time ([search post](https://verkada.com/blog/ai-powered-search),
  [engineering post](https://www.verkada.com/blog/scaling-natural-language-video-search-inside-verkadas-breakthrough/)).
- **The scale number to remember**: Verkada reports a custom time-series vector database
  handling close to a billion hours of video a month across more than a million devices,
  with thousands of organisations sharing infrastructure and keeping data isolated
  (same engineering post; company-reported).
- **LPR has a published envelope**: Latin characters only, no plates of three or fewer
  characters, and plate data plus video keep recording to onboard storage during an
  internet outage ([help centre](https://help.verkada.com/verkada-cameras/analytics/vehicle-analytics/license-plate-recognition-overview-faq)).
- **Release cadence is a design constraint**: Verkada ships capabilities at quarterly
  launches across an installed base of several camera generations, so a model change has
  to be safe on hardware that shipped years ago.
- **The newest surface is agentic**: Catalyst, announced in beta in September 2026, is an
  MCP connector joining Command to third-party AI platforms
  ([open platform updates](https://www.verkada.com/blog/open-platform-updates-september-2026/)).
- **No AI tools in the process.** The onsite confirmation states that artificial
  intelligence tools or aids are not permitted at any stage, and that you need a laptop
  and an IDE you know for the programming blocks.

## 0. Your loop, round by round

The schedule you were sent runs 10:00 to 14:30 at the San Mateo headquarters, five
blocks plus lunch. The recruiter's prep note describes four of them, and the fifth, the
product-manager block, is unexplained, which is itself a signal about what it is for.

| Time | Block | Interviewer | What it grades | Prepare with |
|---|---|---|---|---|
| 10:00 | **Pair programming** | Surendra Telidevara | Code organisation that is "easy to maintain and extensible", edge cases, live debugging, talking while typing. Google is allowed. | [Coding canon](../part16-coding-canon/index.md), [timed drills](../part16-coding-canon/03-timed-drills.md) |
| 11:00 | **Algorithms** | David Mwaura | One or more problems where you design and implement an algorithm. Recruiter points at LeetCode and HackerRank as practice. | [Timed drills](../part16-coding-canon/03-timed-drills.md), [shape drills](../part16-coding-canon/02-shape-drills.md) |
| 12:00 | Lunch | | | |
| 12:30 | **Computer vision** | Song Cao, hiring manager | A conversation that digs into your computer vision experience and background. | §3 below, [Part XX project deep dive](../part20-project-deep-dive/index.md) |
| 13:30 | **Product manager** | Paul Stavropoulos | Not described in the prep note. Treat it as customer sense: who the user is, what a false positive costs them, how you would scope a feature. | §4 below |
| 14:00 | **Culture** | Babak Behzad | Your approach to situations involving colleagues, deadlines and common workplace challenges. | [Behavioural](../part20-project-deep-dive/04-behavioral-leadership.md) |

Four things follow from that table.

**The coding load is front-heavy and it is two different exercises.** Pair programming
is graded on structure and collaboration; the recruiter's wording is about maintainable,
extensible code and about thinking through edge cases and debugging as you write. The
algorithms block is graded on getting a correct, efficient solution. Do not bring the
LeetCode voice to the first block or the architecture voice to the second. In the pair
block, name your interfaces out loud before you fill them in, and write the test case
that breaks your first attempt before the interviewer asks for it.

**The CV block is the one you win on.** It is with the hiring manager and it is scoped
to your experience. Large-scale detection and OCR on real imagery is the Verkada
problem, so your own history is directly on-topic. §3 gives you the five
paradigms their public writing shows they care about; §6 maps your background onto them.

**The PM block is a real interview.** At a company that ships to quarterly launches,
engineers are expected to argue about scope. Have a crisp answer to "a customer says
detection misses people in the dark; what do you do first", and let the answer start
with how you would reproduce and measure, not with a model change.

**Google being allowed in the pair block changes your preparation.** You are not being
tested on recall of an API. You are being tested on whether looking something up costs
you thirty seconds or derails you. Practise with the docs open and a timer running.

!!! warning "Logistics that affect how you perform"
    Bring your own laptop with an IDE you have used this week, or tell the recruiter in
    advance that you want a Verkada laptop. Two coding blocks back to back at 10:00 is
    the hardest part of the day physically, so the only thing worth doing the night
    before is sleeping, not cramming §3.

## 1. The business in one paragraph

Verkada sells cloud-managed physical security to enterprises: cameras first, then access
control, sensors and alarms, all administered from one web platform called Command. The
customer buys hardware and a licence, which puts two hard constraints on every ML
decision. The first is that inference economics are per camera and per month, not per
query, so a model that needs a server-class accelerator for each stream cannot ship. The
second is that the deployed fleet is heterogeneous and long-lived, so a new capability
has to work on silicon chosen years earlier or be gated to the generations that can run
it. Verkada's public engineering writing is mostly product-launch posts with a few
genuinely technical ones, and those few are unusually candid about compute budgets,
which makes them the best preparation material available.

## The ML problems that define the company

| Problem | Why it is hard | Public evidence |
|---|---|---|
| **Always-on detection inside a fixed SoC budget** | Every camera runs continuously. Per-stream cost decides whether a feature exists at all. | 2018 detection post: about one GPU per camera for a continuous YOLOv3, so motion gating instead; on-camera preprocessing cut GPU load roughly tenfold ([blog](https://verkada.com/blog/surveillance-solution-feature-people-vehicle-detection)). |
| **Face recognition on edge silicon, with liveness** | A face-unlock decision needs a second modality, and depth frames are expensive to prepare before they can be fed to a network. | AF64 post: Ambarella CV75, dual inference pipeline, SoC register and scheduler tuning, iToF depth at lower FPS because of post-processing ([blog](https://www.verkada.com/blog/inside-the-af64-how-verkada-unlocked-face-recognition/)). |
| **Free-text retrieval over a continuously growing video corpus** | A query arrives after the video is already recorded, so the expensive encoder cannot run at query time. | Search post: CLIP text encoder for queries, matched against stored embeddings; precomputed ahead of queries ([engineering post](https://www.verkada.com/blog/scaling-natural-language-video-search-inside-verkadas-breakthrough/)). |
| **Multi-tenant storage at video scale** | Close to a billion hours a month across more than a million devices, with per-organisation isolation. | Same post; a custom time-series vector database rather than a general-purpose one (company-reported). |
| **Plate reading with a published accuracy envelope** | A character-level task that works as a scoped domain and fails as a universal reader. | Help centre: Latin characters only, no plates of three or fewer characters; offline recording to onboard storage ([FAQ](https://help.verkada.com/verkada-cameras/analytics/vehicle-analytics/license-plate-recognition-overview-faq)). |
| **Shipping models on a quarterly train to old hardware** | Fine-tuned models have to be validated per camera generation before a launch date. | AI Advantage: custom models on-device, fine-tuned from open-source foundation models, new capabilities at quarterly launches ([PDF](https://docs.verkada.com/docs/verkada-ai-advantage.pdf)). |
| **Misuse of a search box pointed at surveillance video** | Natural-language search over footage of people is a privacy surface, not only a retrieval problem. | Search post: query moderation built into the platform. |

## 2. The stack as publicly described

```mermaid
flowchart LR
  subgraph cam["On the camera (SoC, continuous)"]
    A["Sensor:<br/>image + iToF depth"] --> B["Motion measurement<br/>(cheap, always on)"]
    B --> C["Detection / preprocessing<br/>(gated by motion)"]
    C --> D["Embeddings + metadata"]
    A --> E["Onboard storage<br/>(survives outage)"]
  end
  subgraph cloud["Cloud (sparse, per event)"]
    D --> F["Time-series vector DB<br/>per-organisation isolation"]
    F --> G["Search: match query<br/>embedding against stored"]
    H["CLIP text encoder<br/>(query time)"] --> G
  end
  subgraph client["Command"]
    I["Free-text / voice query"] --> H
    G --> J["Results across all cameras"]
    J --> K["Catalyst MCP connector<br/>(beta, Sept 2026)"]
  end
```

What is **known** from the posts: motion measurement predates detection and was used to
gate it; preprocessing runs on each camera and reduced cloud GPU load; query embeddings
come from a CLIP text encoder and are matched against stored embeddings; the vector
store is custom, time-series shaped, multi-tenant; cameras keep recording locally during
an outage; Catalyst exposes Command through MCP.

What is **inferred** and should be said as inference: that frame or crop embeddings are
computed on the camera, with the cloud storing them. The posts say embeddings are stored and
precomputed and that preprocessing moved to the edge, which makes on-camera embedding
the natural reading, but the division of labour for the image tower is not stated. If
you assert it in the room, say "I would guess, from the preprocessing post" and then say
how you would find out.

## 3. Deep dives

### 3.1 The GPU-per-camera constraint, and the general principle behind it

**The problem.** A security camera runs every second of every day. Any per-frame model
cost is multiplied by the number of streams and by 86,400 seconds, which turns a
reasonable-sounding detector into an unshippable line item.

**The approach.** Verkada's 2018 post reports that continuously running a YOLOv3
detector on every stream would have taken roughly one GPU per camera, so the first
release instead triggered detection from the motion measurement the camera already
computed. Later, preprocessing moved onto each camera and reduced cloud GPU load by
about an order of magnitude. The arithmetic behind that is in
[Hardware, memory and the roofline](../part14-systems/04-hardware-memory-roofline.md),
and the detector architectures in [Detection](../part04-vision/04-detection.md).

**The trade-off.** Motion gating buys a feature that can exist at all, and it pays for
it with recall on anything that moves too little to trip the gate, plus a dependence on
a motion signal that is itself noisy in rain, foliage and headlight glare. The rejected
alternative, continuous detection in the cloud, has better recall and no gate to tune,
and it costs about a GPU per camera. The modern version of the same decision is a cheap
always-on stage plus an expensive gated stage, which is the structure of the whole
pipeline today.

**Sources.** "Verkada's First Step into Computer Vision: Announcing People and Vehicle
Detection" ([blog](https://verkada.com/blog/surveillance-solution-feature-people-vehicle-detection)).

!!! tip "How to say it in the interview"
    "I'd structure an always-on video model as a cheap gate plus an expensive gated
    stage, because the cost is multiplied by streams times seconds, and Verkada's own
    first detection post says a continuous YOLOv3 would have been about a GPU per
    camera. So the question becomes what the gate costs you in recall. I'd measure that
    directly: run the expensive stage ungated on a sampled slice of streams, and report
    recall of the gated pipeline against it, broken out by lighting, weather and object
    size. If the gate is dropping slow-moving people at dusk, that is a specific fix,
    either a lower motion threshold on that slice or a periodic unconditional sweep, and
    I can price both in GPU-hours per camera per month."

### 3.2 Face recognition on an Ambarella CV75: scheduling is the ML problem

**The problem.** A face-unlock decision has a latency budget a human will notice, needs
a second modality so a photograph does not open the door, and has to run on the camera.
The second modality is the expensive one.

**The approach.** The AF64 post describes a dual inference pipeline on an Ambarella CV75,
with the team tuning SoC registers and scheduler priorities so the network stayed fed
under heavy load, and an infrared time-of-flight sensor capturing depth and IR at a
lower frame rate than the image path because those frames need substantial
post-processing before inference. The serving-side reasoning is in
[Inference systems](../part14-systems/03-inference-systems.md); the quantisation and
compilation steps that usually sit behind an edge deployment are in
[Quantization](../part06-llm-training/05-quantization.md).

**The trade-off.** Two asynchronous pipelines at different rates buys liveness without
paying for depth at full frame rate, and it pays in complexity: the fusion step now has
to reason about stale depth, and the worst case is a decision made from an image frame
whose matching depth frame has not arrived. The rejected alternative, running both
modalities at the same rate, is simpler to reason about and does not fit the budget.

**Sources.** "Inside the AF64: how Verkada unlocked face recognition"
([blog](https://www.verkada.com/blog/inside-the-af64-how-verkada-unlocked-face-recognition/)).

!!! tip "How to say it in the interview"
    "On a two-rate pipeline, staleness is what I'd watch first. Your AF64
    post says the depth path runs slower because the frames need post-processing before
    inference, which means at decision time the newest depth frame can be a few frames
    old. I'd make that explicit in the interface: every fused decision carries the age of
    the depth evidence, and the policy refuses to unlock above an age threshold instead
    of silently using old geometry. Then the threshold is a measurable trade-off, false
    rejects against spoof resistance, and I'd tune it on a replay set that includes
    someone walking in fast, which is exactly the case that produces stale depth."

### 3.3 Natural-language video search: move the expensive encoder off the query path

**The problem.** A user types "person wearing a yellow construction hat" and expects
results from every camera in the organisation. The video was recorded before the query
existed, and there is close to a billion hours of it a month.

**The approach.** Verkada's search posts describe a CLIP text encoder turning the query
into an embedding, which is matched against embeddings already stored for the video, with
an in-house model processing video ahead of queries so results come back fast. Storage
is a custom time-series vector database that the company says handles close to a billion
hours of video a month across more than a million devices, designed so thousands of
organisations share infrastructure while their data stays isolated. The contrastive
training that makes a shared text and image space possible is in
[CLIP and contrastive learning](../part08-multimodal/03-clip-contrastive.md); the
retrieval machinery is in [Retrieval and RAG](../part13-retrieval-eval-reliability/01-retrieval-and-rag.md)
and [Visual search](../part17-ml-system-design/06-visual-search-image-retrieval.md).

**The trade-off.** Precomputing embeddings makes the query cheap and the ingest
expensive, and it freezes your choice of image tower: re-embedding the corpus is the
cost of changing the model, which is the dominant migration problem in this design.
Query-time inference would let you swap models freely and would make every search pay
for a forward pass over candidate video, which at this corpus size is not a product. The
second trade-off is the custom store. A general-purpose vector database gives you
maintained ANN indexes for free; a time-series design built around video recency gives
you cheap recency filters, per-tenant partitioning and retention that matches how footage
is actually queried, which is mostly "recently, on these cameras".

**Sources.** "Introducing Verkada's AI-Powered Search"
([blog](https://verkada.com/blog/ai-powered-search)); "Scaling natural language video
search: inside Verkada's breakthrough"
([blog](https://www.verkada.com/blog/scaling-natural-language-video-search-inside-verkadas-breakthrough/));
voice search in the Command mobile app, English only
([February 2026 product updates](https://www.verkada.com/updates/february-2026-product-updates/)).

!!! production "Verkada: AI-powered search"
    Verkada reports replacing predefined attribute filters with free-form text queries
    across all of a customer's cameras, served by matching a CLIP text query embedding
    against embeddings computed in advance, over a custom multi-tenant time-series
    vector store. Scale figures and latency claims are company-reported.

!!! tip "How to say it in the interview"
    "I'd put the image tower on the ingest path and only the text tower on the query
    path, which is what your search post describes, because the corpus is written once
    and queried rarely per hour of footage. The cost I'd plan for up front is
    re-embedding: the day you want a better image tower, you owe a backfill over
    everything you want searchable, so I'd version embeddings, keep the index able to
    hold two versions at once, and run the migration camera-generation by
    camera-generation with search quality measured on a frozen query set. I'd rule out
    query-time encoding of candidate video, since at a billion hours a month that turns
    every search into a batch job. For the ANN choice I'd start with what the recency
    filter implies: most queries are narrow in time and camera, so a partitioned index
    with exact search inside small partitions can beat a global approximate index, and I
    would measure recall at k against brute force on a held-out slice before trusting
    it."

### 3.4 Plate reading: what a published accuracy envelope tells you

**The problem.** Reading plates from a fixed camera is a character recognition problem
under motion blur, oblique angles, night-time glare and plate formats that vary by
jurisdiction.

**The approach.** Verkada runs LPR with edge-based processing and uses it to drive
real-time plate-of-interest alerts. The published envelope is the interesting part:
Latin characters only, no plates of three or fewer characters, and during an internet
outage the camera keeps recording plate data and video to onboard storage. The launch
material describes a design for sites where vehicles move slower than 20 mph, while
current product pages advertise reads at up to 80 mph, so the envelope has moved and the
two numbers are worth knowing as a pair. A Verkada engineering job posting describes the
team as training LPR models and implementing LPR on the edge. The recognition stack
itself is in [OCR and document understanding](../part17-ml-system-design/09-ocr-document-understanding.md)
and [Detection](../part04-vision/04-detection.md).

**The trade-off.** Declaring a narrow envelope (one script, four or more characters, a
speed range) buys a system whose failures are predictable and whose metrics mean
something, and it gives up coverage that a customer may expect. The alternative, a
universal reader, has no honest accuracy number because its error rate depends entirely
on the mix of jurisdictions in front of the camera.

**Sources.** [LPR product page](https://verkada.com/surveillance/license-plate-recognition);
[LPR overview FAQ](https://help.verkada.com/verkada-cameras/analytics/vehicle-analytics/license-plate-recognition-overview-faq);
["License plate interest alerts, higher accuracy detection"](https://verkada.com/blog/license-plate-interest-alerts-higher-accuracy-detection);
[Software Engineer, Computer Vision posting](https://job-boards.greenhouse.io/verkada/jobs/4128624007).

!!! tip "How to say it in the interview"
    "I'd publish the envelope before I published the accuracy, because an LPR number
    without a stated script, character count and speed range is not a number. Your own
    help centre does this: Latin characters, more than three characters. I'd extend the
    same discipline to the operating conditions I cared about, so the spec reads as
    character accuracy and plate-level exact-match at each of a few named slices, night
    versus day, approach angle bands, speed bands. The alerting product then sets the
    threshold for me: a plate-of-interest alert sends a human somewhere, so I'd set the decision threshold from the exact
    match rate on the worst slice rather than the average, and report the recall I gave
    up to get there."

### 3.5 A quarterly train across camera generations

**The problem.** Verkada says it delivers new capabilities at quarterly launches, with
custom models running on-device, frequently fine-tuned from open-source foundation
models. The installed base spans several SoC generations, and the older ones were
specified before the model existed.

**The approach.** The public material does not describe the release machinery, so this is
the part of the loop where you reason instead of citing. The shape the constraints imply:
one trained family per capability, distilled or quantised per target SoC, with a
per-generation acceptance suite; capability gating so a camera that cannot run a model
degrades to the previous behaviour instead of failing; and a shadow period where the new
model runs beside the old one on a sample of real streams. The techniques are in
[Quantization](../part06-llm-training/05-quantization.md),
[Fine-tuning and LoRA](../part06-llm-training/06-fine-tuning-lora.md), and the
monitoring in [ML platform, feature store and monitoring](../part17-ml-system-design/12-ml-platform-feature-store-monitoring.md).

**The trade-off.** A single model family per capability keeps evaluation tractable and
forces the weakest supported SoC to set the architecture. Per-generation architectures
get more out of newer silicon and multiply the validation matrix by the number of
generations, which is the cost that actually bites on a quarterly cadence.

!!! tip "How to say it in the interview"
    "I'd treat the oldest supported SoC as a product requirement rather than a
    constraint to work around, so the architecture is chosen once and the newer
    generations get headroom instead of a different model. Where that leaves real
    accuracy on the table, I'd rather gate the capability by generation than ship two
    architectures, because the validation matrix is what breaks a quarterly cadence. On
    the rollout, I'd run new and old models side by side on a sampled set of live
    streams and compare on agreement plus the handful of slices customers complain
    about, and I'd want that comparison to be the release gate, not an offline test set
    that was collected before the fleet looked like this."

## 4. The product-manager block

The prep note does not describe this block, and thirty minutes with a PM in the middle
of a technical loop is usually about whether an engineer can hold a customer's view of a
model's errors. Three questions worth rehearsing:

* **"A customer says the camera misses people at night. What do you do?"** Start with
  reproduction and measurement, not a model change. Which site, which camera generation,
  what does the gate do on that footage, is this a detection miss or a gating miss. Then
  the options with their costs: threshold change (cheap, costs false positives), a
  night-specific slice in training data (slower, needs labels), hardware guidance (no
  model work, costs the customer money).
* **"How would you decide whether to build a feature?"** Who is the user in the security
  operations centre, what does a false positive cost them in minutes, what does a miss
  cost them in risk, and can it run on the generations already installed.
* **"What would you cut to hit a quarterly launch?"** Have a real answer. Scope the
  envelope down (one script, one speed band, one camera generation) and ship a
  measurable thing, since a general one cannot be measured.

## 5. ML system design: plate-of-interest alerting across the fleet

Run this as a full design even though your schedule has no design block. The CV round
with the hiring manager is where it will surface, and the PM round is where its
trade-offs will. The alternative prompt, natural-language search, is designed in §3.3;
this one is the product your OCR background speaks to directly.

**The prompt.** "A customer wants an alert within seconds when a plate on their watch
list is seen at any of their sites. Design it."

### Clarify and scope

The questions that change the design, and the answers to assume out loud if nobody
supplies them:

* **Where does matching happen?** Per camera against a downloaded list, or in the cloud
  against a central list. This is the whole architecture, so ask first.
* **How big is a watch list, and how fast does it change?** Assume thousands of plates
  per organisation, edited daily.
* **What is the latency target?** Assume seconds, because the response is a human
  walking somewhere.
* **What happens offline?** The help centre says the camera keeps recording plate data
  and video to onboard storage during an outage, so the system has to define whether a
  late alert is delivered or dropped.
* **Precision or recall?** An alert dispatches a person, so this is a precision product
  with a recall floor, and the floor is a contract with the customer.

### Metrics

| Layer | Metric | Why this one |
|---|---|---|
| Model | Plate-level exact match, per slice (angle, speed, lighting) | Character accuracy flatters a reader that gets one character wrong on every plate |
| Model | Detection recall at the plate-crop stage | A plate never cropped can never be read |
| Product | False alerts per camera per day | The number that decides whether the customer keeps the feature on |
| Product | Time from passage to alert, p95 | The response is a human, so the tail is what they experience |
| Fleet | Fraction of reads with confidence below the alert threshold | Your early-warning signal for a site whose geometry is wrong |

### Back-of-envelope

State the assumptions, then do the arithmetic.

* Verkada reports more than a million devices. Assume 5% are plate cameras, so 50,000.
* A moderately busy entrance sees a vehicle every 10 seconds for 12 hours: about 4,300
  passages per camera per day, so roughly $2 \times 10^8$ plate reads per day fleet-wide.
* At 100 bytes of metadata per read, that is about 20 GB per day of plate metadata, which
  is small. The video is the storage cost, and it already exists.
* A watch list of 5,000 plates per organisation is a few hundred kilobytes, which fits
  comfortably on the camera. That single calculation decides the architecture.

### Data and labels

Reads come from production, so label by mining rather than collecting. Sample crops
stratified by the confidence of the current model, label the low-confidence and
disagreement cases, and keep a frozen regression set per site geometry. The expensive
labels are the ones that resolve character confusions, so spend there. Per-customer data
boundaries are a hard constraint: footage from one organisation cannot become training
data for another without an explicit agreement, which shrinks the pool and makes
synthetic plate rendering worth having for format coverage.

### Model

Two stages, because they fail differently. A plate detector producing crops, then a
recognition head on the crop. Keep both on the camera: the detector because it must run
continuously, the recogniser because a plate crop is small and the watch list is local,
so an on-camera match avoids streaming every read to the cloud. Make the recogniser
output a per-character distribution instead of a string, since a watch-list match can
then be computed as a probability over edit distance one, which is what catches the 8
read as a B.

### Serving

The camera holds a Bloom filter or a sorted set of the organisation's watch list, matches
locally, and sends only hits plus a sampled stream of non-hits for monitoring. The cloud
owns list distribution, with a version number per camera so you can tell which cameras
are running a stale list. During an outage, hits queue to onboard storage with their
timestamps; on reconnect, deliver them marked as delayed and let the customer configure a
staleness limit beyond which an alert is logged instead of raised.

### Evaluation and rollout

Offline, exact-match by slice against the frozen regression set. Online, shadow the new
model beside the old one on a sample of cameras and compare alert agreement plus
false-alert rate per site, because a model that improves average accuracy and raises
false alerts at one customer's angled entrance is a regression for that customer. Gate
the release on the worst site, not the mean. Then stage by camera generation.

### Failure modes to raise before you are asked

* A site whose mounting geometry is outside the envelope, which produces a steady stream
  of low-confidence reads that look like a model problem and are an installation problem.
  The fix is a per-site health report, not a model change.
* Watch-list drift, where cameras run different list versions and a customer believes
  coverage they do not have.
* Alert fatigue, which is the real failure. Track whether operators act on alerts, and
  treat a falling action rate as an incident.
* The envelope itself: Latin characters only and more than three characters, per the help
  centre, so a customer in a jurisdiction outside that is a scoping conversation rather
  than an accuracy bug.

!!! tip "How to open this design in the room"
    "Before I draw anything, the question that decides the architecture is where matching
    happens, and I think the arithmetic answers it: a watch list of a few thousand plates
    is a few hundred kilobytes, so it fits on the camera, which means I can match at the
    edge and send only hits. That keeps bandwidth proportional to hits instead of to
    traffic, and it keeps working during an outage, which your help centre says the
    cameras are designed for. The metric I'd hold the system to is plate-level exact
    match per slice and false alerts per camera per day, because the product dispatches a
    human. I'd gate releases on the worst site rather than the average, since one angled
    entrance is how this feature gets turned off."

## 6. Likely interview questions

!!! interview "Q1. Design always-on people detection for a fleet of cameras. What runs where?"
    **Answer sketch.** Cost model first: streams times seconds times per-frame cost. A
    cheap always-on stage on the SoC (motion, or a small detector at low resolution), an
    expensive gated stage, metadata and embeddings to the cloud, video local. Then the
    gate's recall cost measured against an ungated sample. Links:
    [Detection](../part04-vision/04-detection.md),
    [roofline](../part14-systems/04-hardware-memory-roofline.md),
    [inference systems](../part14-systems/03-inference-systems.md).

    !!! tip "How to say it in the interview"
        "I'd start from cost per camera per month, not mAP, because that is
        what decides whether the feature exists; your 2018 post makes the same point when
        it says continuous YOLOv3 would have been about a GPU per camera. So: cheap gate
        on the SoC, expensive stage gated, and then I treat the gate as a model with its
        own recall that I measure against an ungated sample of streams. I'd reject
        cloud-side continuous inference on cost, and I'd flag the risk I am taking on,
        which is that the gate's failures correlate with the cases customers care about,
        slow movement at night. That is why the ungated sample has to be stratified by
        lighting rather than uniform."

!!! interview "Q2. Build natural-language search over a year of footage from 10,000 cameras."
    **Answer sketch.** Shared embedding space, image tower at ingest, text tower at
    query. Storage partitioned by tenant and time; recency-first retrieval; exact search
    inside small partitions before reaching for global ANN. Embedding versioning and
    backfill plan. Evaluation on a frozen query set with recall at k against brute force.
    Moderation on the query path. Links:
    [CLIP](../part08-multimodal/03-clip-contrastive.md),
    [retrieval](../part13-retrieval-eval-reliability/01-retrieval-and-rag.md),
    [visual search](../part17-ml-system-design/06-visual-search-image-retrieval.md).

    !!! tip "How to say it in the interview"
        "The design decision that matters is which tower sits on the query path. I'd put
        only the text encoder there and precompute image embeddings at ingest, which is
        what your search post describes, and then I'd own the consequence, which is
        re-embedding cost when the image tower improves. Concretely I'd version
        embeddings and let the index serve two versions during a migration. For recall I
        would not trust an approximate index on a privacy-sensitive product without
        measuring it, so I'd keep a brute-force path on a sampled slice and report recall
        at k against it as a production metric, not just a launch metric."

!!! interview "Q3. Your plate reader is at 94% character accuracy and a customer is unhappy. Where do you look?"
    **Answer sketch.** Character accuracy is the wrong metric for the product: the alert
    is plate-level exact match. Decompose: detection miss, crop quality, character
    confusion, format assumptions. Slice by angle, speed, lighting, jurisdiction. Then
    threshold the alert on the worst relevant slice. Links:
    [OCR](../part17-ml-system-design/09-ocr-document-understanding.md),
    [evaluation](../part13-retrieval-eval-reliability/02-evaluation.md).

    !!! tip "How to say it in the interview"
        "First I'd change the metric, because the customer experiences plate-level exact
        match and 94% per character on a seven-character plate is a coin flip on the
        plate. Then I'd decompose: is the plate detected at all, is the crop legible, is
        it a character confusion, usually a fixed set like 8 and B, or is it a format
        assumption. Your help centre already scopes the envelope to Latin scripts and
        more than three characters, and I'd want the same explicitness for angle, speed
        and lighting so the number has a domain attached. For the alerting product I'd
        set the threshold from the worst slice the customer actually has, because a false
        alert costs a guard a walk."

!!! interview "Q4. Face unlock with an image path at full rate and a depth path at a lower rate. How do you fuse them?"
    **Answer sketch.** Make evidence age explicit; refuse rather than guess above a
    staleness threshold; tune the threshold on a replay set that includes fast approach.
    Spoof resistance versus false rejects as the governing trade-off. Links:
    [sensor fusion](../part11-perception-autonomy/03-sensor-fusion.md),
    [uncertainty and reliability](../part13-retrieval-eval-reliability/03-uncertainty-reliability.md).

!!! interview "Q5. You need a new detection capability on cameras shipped three years ago. How do you ship it?"
    **Answer sketch.** Oldest supported SoC sets the architecture; quantise and compile
    per target; per-generation acceptance suite; capability gating with graceful
    degradation; shadow deployment on sampled live streams as the release gate. Links:
    [quantization](../part06-llm-training/05-quantization.md),
    [ML platform and monitoring](../part17-ml-system-design/12-ml-platform-feature-store-monitoring.md).

!!! interview "Q6. How would you label training data for a new object class across a million deployed cameras?"
    **Answer sketch.** Mine from production rather than collect: embed, cluster, sample
    the hard and rare clusters, label those. Weak and self-supervised signals where
    labels are expensive. Per-customer data boundaries are a constraint, not a detail.
    Links: [weak supervision and auto-labelling](../part10-self-supervised/03-weak-supervision-and-auto-labeling.md),
    [self-supervised learning](../part10-self-supervised/01-self-supervised-learning.md).

!!! interview "Q7. Natural-language search over surveillance video is a privacy surface. What do you build?"
    **Answer sketch.** Moderation on the query path, which Verkada says it has; tenant
    isolation in storage; audit of who searched what; attribute queries that the product
    refuses to answer. Say plainly that some capabilities should not ship, and that this
    is an engineering decision with a design, not only a policy statement.

!!! interview "Q8. A camera loses internet for six hours. What happens to analytics?"
    **Answer sketch.** Video and plate data keep recording to onboard storage per the
    help centre, so the question is reconciliation: what is computed locally and queued,
    what is recomputed on reconnect, how ordering and duplicate suppression work when a
    backlog flushes, and which alerts are worthless late and should be dropped rather
    than delivered.

!!! interview "Q9. Pair-programming warm-up: design the class structure for a multi-camera event pipeline, then implement one piece."
    **Answer sketch.** This is the maintainability block. Name the seams out loud: a
    frame source, a gate, a detector, a sink, with the detector behind an interface so a
    fake can be injected in tests. Implement the gate, write the test that breaks it
    (empty stream, one frame, a burst), then fix it. Links:
    [coding canon](../part16-coding-canon/index.md).

!!! interview "Q10. What would you measure to know whether the search product is good?"
    **Answer sketch.** Offline: recall at k against brute force on a frozen query set,
    stratified by query type. Online: reformulation rate, time to first useful result,
    abandoned searches, and the investigation-level outcome of whether the operator found
    the clip. Then the slices where it fails: unusual clothing words, non-English
    queries, night footage. Links: [evaluation](../part13-retrieval-eval-reliability/02-evaluation.md).

## 7. What to bring from your background

| Verkada problem | What you have | How to connect it |
|---|---|---|
| Plate reading with a scoped envelope | Large-scale OCR and detection in production | Lead with the envelope discipline: you have shipped a reader whose accuracy was quoted per slice, and you know why plate-level exact match is the metric the product feels. |
| Motion-gated detection and recall loss | Edge perception with recall floors | Your experience with recall thresholds per cluster maps directly onto a gate's recall cost. Bring the method, which is measuring the gated pipeline against an ungated sample. |
| Embeddings over a large corpus | ML systems and retrieval | Talk about re-embedding migrations, index versioning and recall measurement against brute force, which is the part most candidates leave out. |
| Model lifecycle on heterogeneous hardware | Production ML systems ownership | Shadow deployment as a release gate is the story to tell, with the metric that gated it. |
| The PM block | Cross-functional delivery under deadline | Scope a feature down to something measurable, and say what you cut. |

Two habits to bring into the room. Quantify before you architect, because this company's
public writing quantifies before it architects. And when you do not know something about
their internals, say that you are inferring and say how you would check, since the person
across the table knows the answer.

## 8. Sources

**Verkada engineering and product posts**

* "Verkada's First Step into Computer Vision: Announcing People and Vehicle Detection" (2018). [verkada.com/blog/surveillance-solution-feature-people-vehicle-detection](https://verkada.com/blog/surveillance-solution-feature-people-vehicle-detection)
* "Inside the AF64: how Verkada unlocked face recognition". [verkada.com/blog/inside-the-af64-how-verkada-unlocked-face-recognition](https://www.verkada.com/blog/inside-the-af64-how-verkada-unlocked-face-recognition/)
* "Scaling natural language video search: inside Verkada's breakthrough". [verkada.com/blog/scaling-natural-language-video-search-inside-verkadas-breakthrough](https://www.verkada.com/ca/blog/scaling-natural-language-video-search-inside-verkadas-breakthrough/)
* "Introducing Verkada's AI-Powered Search: Setting a New Standard for Conducting Investigations". [verkada.com/blog/ai-powered-search](https://verkada.com/blog/ai-powered-search)
* "Open platform updates" (September 2026), announcing the Catalyst MCP connector in beta. [verkada.com/blog/open-platform-updates-september-2026](https://www.verkada.com/blog/open-platform-updates-september-2026/)
* "February 2026 product updates", AI-powered voice search in the Command mobile app, English only. [verkada.com/updates/february-2026-product-updates](https://www.verkada.com/updates/february-2026-product-updates/)
* "License plate interest alerts, higher accuracy detection". [verkada.com/blog/license-plate-interest-alerts-higher-accuracy-detection](https://verkada.com/blog/license-plate-interest-alerts-higher-accuracy-detection)
* "Customer-centric innovation: how hardware and software teams work together". [verkada.com/blog/customer-centric-innovation-how-hardware-software-teams-work-together](https://www.verkada.com/au/blog/customer-centric-innovation-how-hardware-software-teams-work-together/)

**Product and help-centre documents**

* "Verkada AI Advantage" (PDF): custom on-device models, fine-tuned from open-source foundation models, quarterly launches. [docs.verkada.com/docs/verkada-ai-advantage.pdf](https://docs.verkada.com/docs/verkada-ai-advantage.pdf)
* License Plate Recognition overview and FAQ: Latin characters only, no plates of three or fewer characters, offline recording. [help.verkada.com/verkada-cameras/analytics/vehicle-analytics/license-plate-recognition-overview-faq](https://help.verkada.com/verkada-cameras/analytics/vehicle-analytics/license-plate-recognition-overview-faq)
* License Plate Recognition product page. [verkada.com/surveillance/license-plate-recognition](https://verkada.com/surveillance/license-plate-recognition)

**Roles and interviews (useful for team shape, not for technical claims)**

* Software Engineer, Computer Vision: trains LPR models, implements LPR on the edge. [job-boards.greenhouse.io/verkada/jobs/4128624007](https://job-boards.greenhouse.io/verkada/jobs/4128624007)
* Engineering Manager, Search team, described as owning AI-powered search and computer vision capabilities. [job-boards.greenhouse.io/verkada/jobs/5195995007](https://job-boards.greenhouse.io/verkada/jobs/5195995007)
* Engineering Lead, Computer Vision. [builtin.com/job/engineer/engineering-lead-computer-vision/59742](https://builtin.com/job/engineer/engineering-lead-computer-vision/59742)
* Cerebral Valley interview with Verkada's head of camera software on running computer vision on-device. [cerebralvalley.beehiiv.com/p/verkada-your-ai-powered-enterprise-security-system](https://cerebralvalley.beehiiv.com/p/verkada-your-ai-powered-enterprise-security-system)

**A note on these sources.** Verkada has no research page and no paper trail. Scale and
accuracy figures in the list above are company-reported in marketing or engineering
posts with no independent benchmark, and the pages are written for customers rather than
for reviewers. Cite them as what Verkada says about its own system, which is exactly how
the hiring manager will hear it.
