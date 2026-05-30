# MASSpace Workshop — Verbatim Script

**Paper:** *Effects of Lookahead and Communication Dynamics on Multi-Agent Potential-Field Rover Navigation*
**Authors (in order):** **Timothy Flavin** (first author, algorithm design), Joe Shymanski (engineering and experiments), Sandip Sen (senior author). All at The University of Tulsa.
**Length when read aloud at a normal pace:** approximately 12 minutes
**Slides:** 12

---

## Notes for the reader

- **Authorship matters here.** Joe Shymanski is the *second* author. Timothy Flavin is the first author and the actual algorithm designer. Joe had agreed to present on the team's behalf but is too ill to attend. A natural stand-in opening is: *"Joe Shymanski was scheduled to present this paper on behalf of the team, but is unfortunately ill. I'll read the talk; for any algorithm-design questions, please contact the lead author Timothy Flavin afterward."*
- **For questions during the session,** please refer audience members to Timothy at `timmy-flavin@utulsa.edu`. Joe deliberately did not place his own contact on the questions slide because the technical-design work is Timothy's.
- Pronunciation notes: **SPF** is read "S-P-F" (stochastic potential field). **HiRISE** is "high-rise." **POMDP** is "P-O-M-D-P" (Partially Observable Markov Decision Process). **MCTS** is "M-C-T-S" (Monte Carlo Tree Search). **MARL** is "marl" or "M-A-R-L" — both are acceptable.

---

## [SLIDE 1 — Title]

Hello everyone. The paper is *Effects of Lookahead and Communication Dynamics on Multi-Agent Potential-Field Rover Navigation*.

The authors are Timothy Flavin, who is the lead author and designed the algorithm; Joe Shymanski, who handled engineering and experiments; and Sandip Sen, who is the senior author. All at the University of Tulsa.

Joe was scheduled to present this talk on the team's behalf today, but he is unfortunately ill.

---

## [SLIDE 2 — Decentralized Rover Coverage, for Real]

Future Mars and lunar missions are heading toward multi-rover swarms. NASA's CADRE program for the moon and several planned Mars missions involve teams of small autonomous rovers operating with real constraints: tight bandwidth, communication latency, and only partial observability of the environment.

Each rover must explore, avoid hazardous terrain, and anticipate where its teammates will be — using only the information it has, which is often stale, incomplete, or wrong. Prior terrain maps in this setting come from orbital imagery, and they are noisy. Ground truth is whatever the rover actually visits.

The figure on the right shows a one-kilometer-square slice of real Mars terrain from HiRISE imagery, max-pooled to a thirty-two by thirty-two grid where each cell is about thirty-two meters across.

The question the paper attacks is how three things interact in this kind of lightweight decentralized navigation: predictive lookahead, prior-map error, and communication frequency.

---

## [SLIDE 3 — Stochastic Potential Field Navigation]

The control law the team uses is a stochastic potential field. Each rover picks an action that is a weighted sum of seven spatial force fields.

The seven fields are: the prior estimate of regional danger from the orbital map; the observed danger from what the rover has actually seen so far; visited status of cells, so the rover doesn't repeat itself; teammate locations, which may be stale; path recency, acting as an anti-pheromone to discourage backtracking; boundary constraints; and a Voronoi partition for first-order task allocation among the rovers.

The equation on the right shows the form. Each force, F-sub-i, is the unit vector toward the feature, scaled by mass m-sub-i divided by distance to the power p-sub-i. The action is the weighted sum of these forces, with weights between negative one and positive one. The weights and exponents are optimized using simulated annealing.

This is continuous control without a neural network. It is lightweight and interpretable. Algorithm-side stochasticity — that is, noise injected into the policy — is itself a tuned parameter, which turns out to matter later.

---

## [SLIDE 4 — Real Mars Terrain, Controlled Prior-Map Noise]

The environment is built from real Mars terrain. Sixteen hazard maps derived from HiRISE digital terrain models, max-pooled to a thirty-two by thirty-two grid. Two hazard maps per slice: maximum gradient as a proxy for steepness, and elevation standard deviation as a proxy for roughness.

For belief versus truth: each rover sees a noisy version of the danger map. Ground truth is only revealed by visiting cells. The three panels on the left show, from left to right: the original hazard map; the rover's noise-perturbed belief; and the injected Gaussian noise field.

The reward function on the right rewards newly observed tiles, gives a bonus when full coverage is achieved, and heavily penalizes stuck rovers — that stuck-rover penalty is weighted at one hundred, which dominates short-term coverage gains and forces the optimizer to prioritize rover safety.

---

## [SLIDE 5 — Three Questions, Three Controlled Experiments]

The team controlled three things in a factorial design, each tied to a hypothesis.

Hypothesis one is lookahead crossed with policy noise. Does forward-simulating teammates help or hurt when policies are themselves stochastic?

Hypothesis two is prior-map mismatch. Does lookahead amplify the damage from a wrong terrain prior?

Hypothesis three is communication sufficiency. How much teammate sharing is enough to ground lookahead error?

The trained variants include Global agents, Local agents, Local-plus-Lookahead, Random, and Random-plus-Lookahead. Communication probability p was swept across the range zero to one, with focal points at zero, point oh five, and one point oh. Lookahead depth ranged from zero to ten steps.

---

## [SLIDE 6 — H1: Sparse Comms Bound Lookahead Error]

The first hypothesis result.

Without communication — that's the left plot — high policy-noise weights worsen the lookahead's prediction error. The predicted teammate position drifts faster than the real teammate actually moves, and the error compounds with lookahead depth.

With five percent communication — that's the right plot — the prediction error flattens out across noise levels. Intermittent broadcasts reset the divergence between the rover's model of its teammate and the teammate's actual position.

Five percent is not much. It's about one broadcast every twenty simulation steps. But it is enough.

---

## [SLIDE 7 — H2: Lookahead Amplifies Prior-Map Mismatch]

The second hypothesis result.

As the rover's belief map drifts from the actual terrain, agents *with* lookahead degrade faster than reactive agents do.

A note on reading the plot: color encodes the genome — Global, Local, or Random. Line style encodes whether lookahead is enabled. Dotted lines have lookahead on; solid lines have lookahead off.

The intuition is straightforward. Forward-simulating a wrong world propagates the wrongness. Lookahead amplifies whatever bias is already in the prior map.

---

## [SLIDE 8 — H3: p=0.05 Is the Sweet Spot for Prediction]

The third hypothesis result.

Sweeping the communication probability shows that lookahead prediction error stabilizes around p equals 0.05. Past that point, additional communication buys negligible accuracy improvement.

The implication is a useful design rule for bandwidth-constrained rovers: don't pay for what you can't use. About one broadcast every twenty steps is the operational sweet spot for grounding lookahead error in this setting.

---

## [SLIDE 9 — Past p=0.05, Even "Cheating" Doesn't Help]

Here is the cleanest reading of the three hypotheses taken together.

Recall the H3 sweep from the previous slide. At p equals 0.05, the simulated-annealing-trained Local-plus-Lookahead agent — that's the red curve — reaches roughly the same coverage as the Global and Random agents. The Global and Random agents read the full state directly, which from a partially-observable-Markov-decision-process standpoint is *cheating*.

So once an agent gets a one-in-twenty chance per timestep to correct its model of its teammate, the SPF controller saturates. More information past that point — including unlimited state access — doesn't move the curve. Lookahead is *necessary* to reach the ceiling. But the ceiling itself sits at SPF's reactive-control limit.

The interpretation: sparse correction is enough. Past that, the next architectural step is a controller that can plan over predicted futures — something like Monte Carlo Tree Search or multi-agent reinforcement learning — rather than just sum current forces.

One bonus finding is worth mentioning. Lookahead combined with environmental stochasticity — specifically, the probabilistic stuck events that happen when a rover gets caught on a hazard — acts as an unexpected local-minimum escape mechanism, especially when explicit policy noise isn't available.

---

## [SLIDE 10 — A C++ Engine as the Lasting Contribution]

Looking past the algorithm itself, the lasting contribution of this work is the testbed.

The team built a custom multi-agent coverage environment in C++. It uses OpenMP for parallelization and zero-copy PyTorch tensor sharing so it can plug into modern reinforcement-learning pipelines without overhead. It runs on thirty-two by thirty-two hazard maps derived from real HiRISE imagery — not toy gridworlds.

Critically, the engine is designed to support MCTS and MARL rollouts directly, without re-engineering. That's the natural follow-up for resolving the SPF-saturation finding from the previous slide.

Whether or not SPF turns out to be the right final algorithm, this engine is reusable infrastructure for the broader multi-agent space-robotics community.

---

## [SLIDE 11 — Takeaways]

Four points to take away.

Sparse communication — about five percent per timestep — is sufficient to bound teammate-prediction error under lookahead.

At that communication level, local-plus-lookahead agents match even agents with full state access. SPF saturates whether the partial-observability constraint is honored or not.

Lookahead combined with environmental stochasticity acts as an unexpected local-minimum escape mechanism.

The roadmap is controllers that can plan over predicted futures — MCTS, MARL — along with global discovery-value rewards, finer-grained terrain, and realistic communication models.

---

## [SLIDE 12 — Thank You]

Thank you. For technical and algorithm-design questions on this work, please reach the lead author, Timothy Flavin, at `timmy-flavin@utulsa.edu`.

Joe Shymanski apologizes for not being able to present in person.
