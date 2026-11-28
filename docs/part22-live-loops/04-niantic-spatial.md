# Niantic Spatial

> **Why this matters at staff level.** Niantic Spatial is the rare company whose core
> product is a classical 3D computer vision problem, visual relocalisation, pushed to
> global scale and then partly replaced by a learned model. They publish real research,
> including the ACE paper that their positioning system ships, so this loop is graded on
> actual 3D geometry: poses, scale, scene coordinates, and why a neural map beats a point
> cloud for coverage and loses to it for precision.

## TL;DR: the interview card

- **The product**: a Visual Positioning System that tells a device its 6DoF pose from a
  camera image, which is what anchors AR content and what a robot needs where GPS gives
  metres ([Localize](https://www.nianticspatial.com/products/localize)).
- **Two map representations, one service**: VPS builds classical structure-from-motion 3D
  maps per place, plus a neural map, and the Large Geospatial Model is the shared model
  intended to link those local maps so it can localise from viewpoints it has not
  directly seen ([LGM post](https://www.nianticspatial.com/blog/largegeospatialmodel)).
- **VPS 2.0 switches modes with coverage**: centimetre-level precision in pre-scanned
  areas, and broader 3DoF position and heading elsewhere without a prior scan
  ([VPS 2.0](https://nianticspatial.com/blog/vps2)).
- **Metric grounding is the stated differentiator**: unlike generative 3D models that
  output unscaled assets, the LGM is tied to metric space, so its estimates carry
  real-world scale (LGM post).
- **The data moat**: the company reports training on more than 30 billion posed
  real-world images, originally from player-contributed scans of public places
  ([llms.txt](https://nianticspatial.com/llms.txt), LGM post).
- **The paper that ships**: ACE, CVPR 2023, by Brachmann, Cavallari and Prisacariu.
  Scene coordinate regression that compiles a scene into about 4 MB of MLP weights in
  roughly 5 minutes on one consumer GPU, reported as up to 300x faster mapping than
  previous scene coordinate regression at comparable accuracy, and deployed as part of
  Niantic's VPS ([arXiv:2305.14059](https://arxiv.org/abs/2305.14059),
  [project page](https://nianticlabs.github.io/ace)).
- **The extreme end**: map-free relocalisation, which pairs scene-agnostic relative pose
  regression with a single reference frame for near-instant relocalisation.
- **Your round**: 60 minutes with a senior computer vision engineer, depth and breadth in
  3D CV, CV and ML, plus a hands-on 3D CV coding problem in Coderbyte. AI assistance is
  explicitly not allowed.

## 0. Your loop, round by round

| Block | With | What it grades | Prepare with |
|---|---|---|---|
| 60 minutes, 3D CV depth plus hands-on coding in Coderbyte | Rohan Chacko, Senior Computer Vision Engineer | Two halves: a conversation where the team asks for specific examples of your work and digs into applicable CV and ML topics, then a 3D CV coding problem in a shared IDE. | §3 below, [Part XXI geometry chapters](../part21-zipline-offboard/01-frames-and-camera-geometry.md), [coding canon](../part16-coding-canon/index.md) |

This round has already happened once in your process, so read this page two ways: as the
retrospective that tells you which answers were the weak ones, and as preparation for the
next round, which at this company is likely to go deeper on the same material with more
people.

**What "hands-on 3D CV coding" means in practice.** Not LeetCode. Expect something like:
triangulate a point from two views, implement PnP or its RANSAC wrapper, compose and
invert rigid transforms without getting the convention backwards, project points with
distortion, or compute a reprojection error and minimise it. These are short to write and
unforgiving about conventions, which is the actual test. Part XXI exists for this: its
[frames and camera geometry](../part21-zipline-offboard/01-frames-and-camera-geometry.md)
and [two-view geometry](../part21-zipline-offboard/02-two-view-geometry.md) chapters are
the same material this round draws on, and its
[coding drills](../part21-zipline-offboard/coding-drills.md) are the right rehearsal.

!!! warning "The convention trap"
    Half the mistakes in a 3D CV coding round are sign and direction errors: whether your
    pose is camera-from-world or world-from-camera, whether a quaternion is scalar-first,
    whether rotation then translation or the reverse. Write the convention as a comment at
    the top of the function before you write the function, out loud. It costs ten seconds
    and it is the difference between a clean solution and a debugging session.

## 1. The business in one paragraph

Niantic Spatial is the enterprise and platform company carved out of Niantic's mapping
work, selling spatial infrastructure instead of games: a positioning service, 3D maps,
and tooling for AR, robotics and defence customers. The asset underneath is the scan
data accumulated from years of player-contributed scans of public places, which the
company reports as more than 30 billion posed images, and the strategy is to turn that
into a model as well as a map. That is the whole interview framing: a classical
pipeline with excellent precision where it has coverage, a learned model that generalises
where it does not, and a product that has to decide which one to use for a given request.

## The ML problems that define the company

| Problem | Why it is hard | Public evidence |
|---|---|---|
| **6DoF relocalisation from a single image** | Recover position and orientation in a prior map under changed lighting, season, occlusion and viewpoint. | [Localize](https://www.nianticspatial.com/products/localize): near-centimetre 6DoF in mapped areas against metre-scale GPS (company-reported). |
| **Mapping fast enough to be a product** | Classical mapping is slow per scene; a product needs new places to become usable quickly. | ACE: scene compiled into about 4 MB of weights in roughly 5 minutes on one consumer GPU, up to 300x faster mapping than prior scene coordinate regression ([arXiv:2305.14059](https://arxiv.org/abs/2305.14059)). |
| **Localising from unseen viewpoints** | A map built from one set of paths fails from a viewpoint nobody walked. | LGM post: a shared model linking local maps so it can localise from viewpoints it has not directly seen. |
| **Keeping estimates metric** | AR and robotics need real-world scale, which generative 3D models do not provide. | LGM post: tied to metric space, unlike generative models producing unscaled assets. |
| **Degrading gracefully with coverage** | Most of the world is unscanned, and the product has to return something there. | VPS 2.0: automatic switching between centimetre-level in pre-scanned areas and 3DoF position and heading elsewhere. |
| **Scaling training to tens of billions of posed images** | Data at that volume makes sampling, deduplication and privacy the engineering problem. | Company-reported 30 billion posed images; scans of public places. |

## 2. The stack as publicly described

```mermaid
flowchart LR
  subgraph build["Map building"]
    A["User / player scans<br/>(Scaniverse, in-game)"] --> B["SfM: posed images,<br/>sparse 3D points"]
    B --> C["Per-scene ACE network<br/>~4 MB, ~5 min to train"]
    B --> D["Training corpus:<br/>30B+ posed images"]
    D --> E["Large Geospatial Model<br/>(shared, links local maps)"]
  end
  subgraph serve["Localisation request"]
    F["Query image<br/>from device"] --> G{"Coverage?"}
    G -->|"pre-scanned"| H["Scene coordinate regression<br/>+ PnP RANSAC -> 6DoF"]
    G -->|"unmapped"| I["3DoF position + heading<br/>no prior scan"]
    E --> H
    C --> H
    H --> J["Metric pose,<br/>centimetre-level claimed"]
  end
```

**Known**: VPS builds SfM maps per place plus a neural map; ACE is a scene coordinate
regression method deployed in VPS with the stated mapping time and model size; the LGM is
positioned as a shared model linking local maps, trained on a reported 30 billion posed
images, and tied to metric space; VPS 2.0 switches between a precise mapped mode and a
3DoF unmapped mode.

**Inferred**: that the serving path runs scene coordinate regression followed by PnP with
RANSAC is the standard way to turn predicted scene coordinates into a pose and is what
the ACE paper's formulation implies, but the production serving stack is not published.
The decision logic behind mode switching is not published either.

## 3. Deep dives

### 3.1 Scene coordinate regression, and why ACE made it shippable

**The problem.** Classical relocalisation matches local features in the query image
against a point cloud with descriptors, then solves for pose. It works well and it needs
the point cloud and its descriptors at query time, which is a large artefact per scene.
Scene coordinate regression replaces the map with a network: for each pixel, predict the
3D point in scene space that it sees, then solve for the pose that explains those
correspondences. The map becomes weights, which is small, and the historical problem was
that training one took hours per scene.

**The approach.** ACE splits the network into a scene-agnostic convolutional backbone,
trained once, and a small scene-specific head, trained per scene. Because the backbone's
features are fixed, the head can be trained on a large batch of features gathered from
across the mapping images instead of image by image, which is where the reported speedup
comes from: a scene compiles into roughly 4 MB of MLP weights in about 5 minutes on a
single consumer GPU, which the paper reports as up to 300x faster mapping than previous
scene coordinate regression at comparable accuracy. Pose then comes from the predicted
2D-to-3D correspondences through PnP inside a RANSAC loop. The geometry behind that step
is in [Part XXI's two-view geometry chapter](../part21-zipline-offboard/02-two-view-geometry.md)
and [SfM and bundle adjustment](../part21-zipline-offboard/03-sfm-and-bundle-adjustment.md);
the general 3D machinery is in [3D perception](../part04-vision/07-3d-perception.md).

**The trade-off.** Scene coordinate regression buys a tiny map and removes descriptor
matching at query time, and it ties you to a per-scene artefact that has to be trained
and shipped, plus a backbone whose features set your ceiling. Feature matching against a
point cloud buys interpretability and easy incremental updates, since adding images means
adding points, and costs storage and query-time matching. The reason the ACE trade-off
became attractive is mapping time: five minutes per scene turns map building into
something a product can do on demand.

**Sources.** Brachmann, Cavallari, Prisacariu, "Accelerated Coordinate Encoding: Learning
to Relocalize in Minutes using RGB and Poses", CVPR 2023
([arXiv:2305.14059](https://arxiv.org/abs/2305.14059),
[CVPR open access](https://openaccess.thecvf.com/content/CVPR2023/papers/Brachmann_Accelerated_Coordinate_Encoding_Learning_to_Relocalize_in_Minutes_Using_RGB_CVPR_2023_paper.pdf),
[project page](https://nianticlabs.github.io/ace)); Niantic's own post on the paper
([research-ace](https://nianticlabs.com/news/research-ace)).

!!! tip "How to say it in the interview"
    "The move I find most interesting in ACE is where the scene-specific capacity sits.
    Freezing a scene-agnostic backbone means the per-scene training problem becomes a
    small head over cached features, so you can train on a large shuffled batch of
    features from across all the mapping images instead of iterating image by image, and
    that is what buys the mapping time. The cost is that the backbone's features are your
    ceiling: anything it cannot represent, the head cannot recover. If I owned this I'd
    want to know how often the backbone is the limiting factor by measuring the pose error
    you get with ground-truth scene coordinates fed in, which separates the head's error
    from the backbone's."

### 3.2 Why a neural map and an SfM map coexist

**The problem.** A classical map is precise where it has observations and empty
everywhere else. A product that promises a pose in a city cannot be a collection of
holes.

**The approach.** Niantic's public framing is both: SfM maps per place, a neural map, and
the LGM as the shared model that links local maps so that localisation becomes possible
from viewpoints not directly observed. VPS 2.0 makes the duality explicit in the product
by switching modes with coverage, giving centimetre-level precision where there is a prior
scan and 3DoF position and heading where there is not. The self-supervised and
representation-learning side of this is in
[self-supervised learning](../part10-self-supervised/01-self-supervised-learning.md), and
the generalisation argument is the same one behind
[perception foundation models](../part11-perception-autonomy/01-perception-foundation-models.md).

**The trade-off.** The precise mode buys accuracy and requires a scan, which is an
acquisition cost and a freshness liability, since the world changes. The general mode
buys coverage and gives up degrees of freedom and precision. The interesting engineering
is in the switch: a product that silently degrades from centimetres to metres has told
the application nothing, so the pose has to arrive with its mode and its uncertainty
attached.

!!! tip "How to say it in the interview"
    "The part I'd want to own is the mode decision, because from the application's side a
    pose without its uncertainty is dangerous. If an AR anchor or a robot's controller
    gets a 3DoF estimate that it treats as a 6DoF centimetre fix, that failure is silent
    and it happens at the coverage boundary, which is exactly where users are. So I'd
    return pose, mode, and a covariance, and I'd evaluate at the boundary specifically:
    hold out images from the edges of mapped regions and measure how well the system knows
    that it does not know. Calibration of that uncertainty matters more to me than a
    headline accuracy number."

### 3.3 Metric scale, and why it is the differentiator they claim

**The problem.** A monocular reconstruction is scale-ambiguous: the same images are
consistent with a small scene nearby and a large scene far away. Generative 3D models
output unscaled geometry for the same reason. AR content that sits on a real table, and a
robot that must not drive into a wall, both need metres.

**The approach.** Scale comes from something outside the images: known camera baselines,
IMU integration, a depth sensor, object priors, or a prior map whose scale is already
fixed. Niantic's claim is that the LGM is tied to metric space, which follows from being
trained on posed images where the poses carry scale. In an interview, the valuable thing
is being able to explain where the scale enters and what happens when the source of scale
is unreliable. The relevant derivations are in
[geometry](../part04-vision/06-geometry.md) and
[Part XXI's SfM chapter](../part21-zipline-offboard/03-sfm-and-bundle-adjustment.md).

**The trade-off.** Deriving scale from a prior map inherits the map's scale errors and is
free at query time. Deriving it from on-device inertial data is independent of the map and
drifts, with the drift depending on motion. Using both and reconciling them is what a
production system does, which makes consistency between them a monitorable signal.

!!! tip "How to say it in the interview"
    "Scale has to come from outside the pixels, so my first question for any monocular
    pipeline is which component owns it. If it is the prior map, then map scale error
    propagates into every pose and I'd want to know how the map's scale was established.
    If it is the IMU, the error is drift and it depends on how the user moved. In a
    product I'd take both and treat their disagreement as a health signal, because a
    growing gap between inertial scale and map scale is the earliest warning that the map
    is stale or the device is somewhere other than where it thinks."

### 3.4 Map-free relocalisation: the extreme case worth knowing

**The problem.** Mapping takes time and permission. For a place with one reference image
and nothing else, you still want a usable pose.

**The approach.** Niantic's related work describes map-free relocalisation as coupling
scene-agnostic relative pose regression with a single reference frame for practically
instant relocalisation. The pose is relative to that frame instead of to a global map,
which is enough for many AR interactions. The trade-off is explicit and worth saying: you
give up absolute accuracy and global consistency to remove the mapping step entirely.

**Where it matters in the interview.** It is the clean illustration of the spectrum this
company lives on, from a fully scanned scene with centimetre poses, through a learned
global model, to a single image and a relative pose. Being able to place a product
requirement on that spectrum is the senior behaviour.

## 4. ML system design: a visual positioning service for a city

**The prompt.** "A robotics customer wants 6DoF pose from a single camera anywhere in a
city, at 10 Hz, on a device with a modest GPU. Design it."

### Clarify and scope

* **Coverage expectation?** A city is mostly unscanned, so establish whether the customer
  accepts degraded modes outside scanned corridors. This determines whether you are
  building one system or two.
* **What accuracy, and for what?** Centimetres for AR anchoring is a different system
  from a half-metre for navigation. Ask what breaks if the pose is wrong by a metre.
* **On-device or server?** 10 Hz over a network is a latency and connectivity bet; say
  which you are taking.
* **How fresh must the map be?** Construction, seasons and foliage are the real failure
  source, so ask how often the city changes and who re-scans it.
* **Privacy?** Images of public places containing people, uploaded continuously, is a
  policy constraint that shapes the architecture.

### Metrics

| Layer | Metric | Why this one |
|---|---|---|
| Pose | Median and 95th percentile translation and rotation error, by coverage class | The tail is what makes an anchor visibly wrong |
| Pose | Recall at a threshold, which is the fraction of queries localised within tolerance | A refused query is better than a wrong pose, so measure both separately |
| Calibration | Agreement between reported uncertainty and actual error | The mode switch is only safe if uncertainty is honest |
| Map | Time from scan to usable map | ACE's five minutes is the bar the product was designed around |
| Serving | End-to-end latency p99 at 10 Hz, and bandwidth per minute | Decides on-device versus server |
| Freshness | Error as a function of map age, per scene | Tells you the re-scan cadence instead of guessing it |

### Back-of-envelope

* A scene at about 4 MB of ACE weights, with scenes every 50 m along mapped corridors:
  200 scenes per square kilometre is 800 MB, so a city of 100 square kilometres of
  corridors is tens of gigabytes. That number decides the obvious thing: you cannot ship
  the whole city to the device, so you stream the scenes near a coarse position prior.
* At 10 Hz with a 1-megapixel query, server-side localisation means roughly 10 images per
  second per device. At 200 KB per compressed image that is 2 MB/s per device, which is
  not viable for a fleet, so the query path has to be on-device with the map streamed in,
  or the frame rate has to come down with inertial odometry filling the gaps.
* That last point is the design: VPS fixes drift at 1 to 2 Hz, visual-inertial odometry
  carries the pose between fixes at 10 Hz.

### Data and labels

Maps come from scans, so the data engine is an acquisition problem: which corridors get
scanned, by whom, how often, and how a bad scan is detected before it becomes a bad map.
Ground truth for evaluation is the hard part, because the thing you want to measure is
pose error and your best pose estimate is the system itself. The usual answer is a
higher-grade reference, which means survey-grade equipment or a careful multi-session
bundle adjustment treated as truth, on a small set of evaluation routes. Say explicitly
that you would not evaluate against your own pipeline's output.

### Model

Scene coordinate regression per mapped scene, in the ACE shape: frozen scene-agnostic
backbone, small per-scene head, pose from PnP in a RANSAC loop. A learned global model for
the unmapped case, returning fewer degrees of freedom with calibrated uncertainty. A
coarse place-recognition step first to choose which scene heads to try, because running
every head is not an option. On-device visual-inertial odometry between fixes.

### Serving

Device holds the backbone once, streams scene heads for its neighbourhood based on a
coarse prior, runs localisation locally at a low rate, and fuses with odometry at the
output rate. The server owns map building, scene distribution and versioning. Every pose
response carries mode, uncertainty and the map version it came from, which is what makes
a regression diagnosable later.

### Evaluation and rollout

Evaluate on held-out sessions captured at different times of day and seasons from the
mapping sessions, since same-session evaluation hides exactly the failure the product
has. Slice by coverage class, time since map build and lighting. Roll out map versions
per scene with the previous version retained, so a bad scan can be reverted at scene
granularity instead of city granularity.

### Failure modes to raise before you are asked

* Map staleness after construction, which produces confident wrong poses rather than
  refusals, since the features that moved are still matched.
* Repetitive structure, the classic relocalisation failure: a corridor of identical
  columns localises to the wrong column with high confidence.
* The coverage boundary, where mode switching happens and where the uncertainty estimate
  has to be trusted.
* Scale drift disagreement between inertial and map scale, which is a leading indicator
  of both of the above.
* Privacy: continuous upload of public-place imagery, which argues for on-device
  localisation on grounds beyond latency.

!!! tip "How to open this design in the room"
    "The arithmetic settles the first architectural question for me. At a few megabytes
    per scene and scenes every fifty metres, a city is tens of gigabytes, so the map
    cannot live on the device; and at 10 Hz with megapixel queries the images cannot go to
    a server. So the design is forced: localise on-device against streamed scene weights,
    run VPS at one or two hertz to fix drift, and carry the pose between fixes with
    visual-inertial odometry. Then the two things I'd insist on are that every pose
    carries its mode and uncertainty, because the coverage boundary is where silent
    failure lives, and that evaluation uses sessions from a different season than the
    mapping sessions, because same-session evaluation hides the only failure that matters."

## 5. Likely interview questions

!!! interview "Q1. Explain scene coordinate regression against feature matching. When would you pick each?"
    **Answer sketch.** SCR predicts 3D scene points per pixel and solves PnP; matching
    compares descriptors against a point cloud. SCR for small artefacts and fast mapping;
    matching for incremental updates, interpretability and very large scenes. Then the ACE
    numbers as the reason the trade shifted. Links:
    [3D perception](../part04-vision/07-3d-perception.md),
    [two-view geometry](../part21-zipline-offboard/02-two-view-geometry.md).

!!! interview "Q2. Triangulate a 3D point from two views. Code it, then tell me when it is ill-conditioned."
    **Answer sketch.** Linear triangulation by DLT, then the conditioning discussion:
    small baseline relative to depth, points near the baseline, and the fact that
    reprojection error is the quantity to minimise rather than algebraic error. Links:
    [two-view geometry](../part21-zipline-offboard/02-two-view-geometry.md),
    [coding drills](../part21-zipline-offboard/coding-drills.md).

!!! interview "Q3. Why is monocular reconstruction scale-ambiguous, and where does scale come from in a product?"
    **Answer sketch.** §3.3: the projective ambiguity, then the sources of scale, then the
    production answer of using two sources and monitoring their disagreement.

!!! interview "Q4. You localise confidently to the wrong place in a repetitive corridor. Fix it."
    **Answer sketch.** The failure is place recognition, not pose. Fixes: use a motion
    prior to reject topologically impossible jumps, require temporal consistency across
    several frames before accepting a relocalisation, keep multiple pose hypotheses and
    disambiguate over time, and detect the symptom by monitoring relocalisation jumps
    inconsistent with odometry.

!!! interview "Q5. How do you evaluate a localisation system without a better localisation system?"
    **Answer sketch.** A higher-grade reference on a small set of routes, multi-session
    bundle adjustment treated as truth, and the explicit statement that evaluating against
    your own pipeline measures self-consistency rather than accuracy. Then recall and
    error reported separately, so refusals are not scored as successes. Links:
    [evaluation](../part13-retrieval-eval-reliability/02-evaluation.md).

!!! interview "Q6. How would you decide when to re-scan a place?"
    **Answer sketch.** Make it measurable: track inlier ratio and pose uncertainty per
    scene over time, and re-scan when they degrade past a threshold rather than on a
    calendar. Cross-check with disagreement between inertial and map scale.

!!! interview "Q7. What would you do with 30 billion posed images that you cannot do with 30 million?"
    **Answer sketch.** Train a scene-agnostic representation strong enough that per-scene
    capacity becomes small, which is precisely the ACE argument, and attempt the
    generalisation to unseen viewpoints that the LGM post describes. Then the honest
    constraints: deduplication, geographic imbalance, and the privacy and consent story
    behind imagery of public places. Links:
    [self-supervised learning](../part10-self-supervised/01-self-supervised-learning.md),
    [scaling laws](../part06-llm-training/02-scaling-laws.md).

!!! interview "Q8. A robot needs pose at 10 Hz on modest hardware. What runs where?"
    **Answer sketch.** The §4 answer: backbone on-device, scene heads streamed, VPS at 1
    to 2 Hz, odometry at 10 Hz, every pose carrying mode and uncertainty.

## 6. What to bring from your background

| Niantic Spatial problem | What you have | How to connect it |
|---|---|---|
| 3D geometry under production constraints | Crosswalk and novel-object 3D detection work | This is the closest fit in your history. Lead with the frames and calibration discipline, since that is what a 3D CV round probes. |
| Confident wrong answers | Recall floors and precision contracts | Reframe localisation failure as a precision problem: a refused pose is cheap, a wrong pose is not. |
| Large-scale image pipelines | OCR and detection at fleet scale | Deduplication, geographic imbalance and mining hard cases are the same problems at a different scale. |
| Shipping to devices | Edge perception | Streaming model artefacts, versioning them, and reverting at fine granularity. |

For the coding half, rehearse by hand: rigid transform compose and invert, project with
intrinsics, DLT triangulation, PnP with RANSAC, and reprojection error. Write the
convention comment first every time.

## 7. Sources

**Papers**

* Brachmann, Cavallari, Prisacariu, "Accelerated Coordinate Encoding: Learning to Relocalize in Minutes using RGB and Poses" (CVPR 2023). [arXiv:2305.14059](https://arxiv.org/abs/2305.14059); [CVPR open access PDF](https://openaccess.thecvf.com/content/CVPR2023/papers/Brachmann_Accelerated_Coordinate_Encoding_Learning_to_Relocalize_in_Minutes_Using_RGB_CVPR_2023_paper.pdf); [project page and code](https://nianticlabs.github.io/ace)
* Niantic's own summary of the ACE paper and its CVPR 2023 submissions. [nianticlabs.com/news/research-ace](https://nianticlabs.com/news/research-ace)

**Company posts**

* "Building a Large Geospatial Model to Achieve Spatial Intelligence": SfM maps plus a neural map, the LGM linking local maps, metric grounding, player-contributed scans. [nianticspatial.com/blog/largegeospatialmodel](https://www.nianticspatial.com/blog/largegeospatialmodel); also published at [nianticlabs.com/news/largegeospatialmodel](https://nianticlabs.com/news/largegeospatialmodel)
* VPS 2.0 announcement: global scale, automatic mode switching, centimetre-level in pre-scanned areas, 3DoF without a prior scan. [nianticspatial.com/blog/vps2](https://nianticspatial.com/blog/vps2)
* Localize product page: 6DoF accuracy claims against GPS. [nianticspatial.com/products/localize](https://www.nianticspatial.com/products/localize)
* Scaniverse. [nianticspatial.com/blog/scaniverse](https://www.nianticspatial.com/blog/scaniverse)
* "World models" (2026). [nianticspatial.com/blog/world-models-2026](https://nianticspatial.com/blog/world-models-2026)
* LGM and embodied AI. [nianticspatial.com/blog/lgm-embodied-ai](https://www.nianticspatial.com/blog/lgm-embodied-ai)
* Reported training scale of more than 30 billion posed images. [nianticspatial.com/llms.txt](https://nianticspatial.com/llms.txt)

**Related chapters in this book**

* [Part XXI: frames and camera geometry](../part21-zipline-offboard/01-frames-and-camera-geometry.md), [two-view geometry](../part21-zipline-offboard/02-two-view-geometry.md), [SfM and bundle adjustment](../part21-zipline-offboard/03-sfm-and-bundle-adjustment.md), [learned 3D and splats](../part21-zipline-offboard/04-learned-3d-and-splats.md)
* [Geometry](../part04-vision/06-geometry.md) and [3D perception](../part04-vision/07-3d-perception.md)

**A note on these sources.** Accuracy and scale figures from product pages and company
blogs are company-reported with no independent benchmark. The ACE numbers are from a
peer-reviewed CVPR paper and can be cited as such.
