# MASSpace — Lookahead & Communication Talk Script (2nd-author talk)

- **Talk:** Effects of Lookahead and Communication Dynamics on Multi-Agent Potential-Field Rover Navigation
- **Length:** 10–15 minutes + Q&A
- **Delivery:** remote (video). **Third** AAMAS-week talk (after RaD-AI workshop and ALA; before the AAMAS main-track SAD-RL session). This deck is standalone — no SARL cross-references.
- **Presenter:** Joe Shymanski (second author) on behalf of the team
- **Lead author:** Timothy Flavin (algorithm design)
- **Slides:** 12
- **Core message:** Sparse comms ($p=0.05$) bound lookahead prediction error in multi-rover SPF — and at that comms level, local+lookahead matches even agents with full state access. SPF saturates fast; the next step is a controller that can plan over predicted futures (MCTS, MARL).

**Pacing budget:** ~760 sec body (about 12:40), leaving 2–3 min for Q&A in a 15-min slot. For a 10-min slot, drop slides 4 *or* 10 (see cut points marked below).

**HONESTY FRAMING — read before delivering:**
You did substantial engineering work (C++ engine, experiment pipeline). Timothy designed the algorithm and led the analysis. Speak first-person plural ("we") for collective findings; when a question targets a *design choice*, attribute to Timothy explicitly ("Timothy's design choice there was..."). Don't oversell expertise you don't have — the audience will respect honesty over bluffing.

---

## Slide 1 — Title (target 30s, cumulative 0:30)

**Opening line:** "Hi, I'm Joe Shymanski from the University of Tulsa, presenting on behalf of the team — first author is Timothy Flavin, who led this work. Sandip Sen supervised."

- Make the team structure clear up front. It's not hiding anything; it sets expectations.

→ Click.

## Slide 2 — Decentralized Rover Coverage, for Real (target 65s, cumulative 1:35)

**Opening line:** "Future Mars and lunar missions are heading toward multi-rover swarms, and the constraints are unforgiving."

- Beats:
  - NASA CADRE, planned Mars swarms — real systems with real bandwidth and latency limits.
  - Each rover sees only partial information, anticipates teammates, and trusts terrain maps it didn't build.
  - The HiRISE orbital priors are noisy; ground truth is whatever the rover finds.
  - "We're asking how three things interact: lookahead, prior-map error, and how often rovers talk."

## Slide 3 — Stochastic Potential Field Navigation (target 80s, cumulative 2:55)

**Opening line:** "The control law is a stochastic potential field. Each rover picks an action that's a weighted sum of seven force fields."

- Beats:
  - List the seven fields quickly — don't recite verbatim, just point.
  - Each force has the inverse-power form on the right; weights and exponents are optimized via simulated annealing.
  - Continuous control, no neural net — lightweight and interpretable.
  - "Algorithm-side stochasticity is itself a tuned parameter — that turns out to matter later."

## Slide 4 — Real Mars Terrain, Controlled Prior-Map Noise (target 70s, cumulative 4:05)

**Opening line:** "The environment is built from real HiRISE Mars terrain — 16 hazard maps."

- Beats:
  - Real DTMs → max-gradient + elevation-std hazard maps → 32×32 grid (each cell ~32 m).
  - The middle picture is the rover's *belief* — we control how wrong it is.
  - Fitness function on the right: reward newly observed tiles, heavy penalty for stuck rovers (×100).
  - "This is where future Mars missions actually have to drive."

> **10-minute cut:** if pressed for time, you can skip Slide 4 (the terrain detail) and bridge straight from Slide 3 to Slide 5.

## Slide 5 — Three Questions, Three Controlled Experiments (target 55s, cumulative 5:00)

**Opening line:** "We controlled three things in a factorial design."

- Beats:
  - H1: lookahead × policy noise.
  - H2: prior-map mismatch.
  - H3: communication probability sweep.
  - Trained variants and the comms levels — read the line quickly.

## Slide 6 — H1: Sparse Comms Bound Lookahead Error (target 80s, cumulative 6:20)

**Opening line:** "First hypothesis. Without communication, lookahead falls apart when policies are noisy."

- Beats:
  - Left plot: no comms. As policy noise grows, the predicted teammate position drifts faster than the real teammate moves. MSE explodes.
  - Right plot: with 5% comms. The drift is bounded. The intermittent broadcast resets the divergence.
  - "Five percent isn't much — once every ~20 simulation steps."

## Slide 7 — H2: Lookahead Amplifies Prior-Map Mismatch (target 70s, cumulative 7:30)

**Opening line:** "Second hypothesis. Forward-simulating a *wrong* world propagates that wrongness."

- Beats:
  - X-axis is injected prior-map noise; Y is fitness.
  - Agents with lookahead degrade faster than reactive ones as priors get noisier.
  - Local agents feel it more than Global (which see truth).
  - "Lookahead amplifies whatever bias is in the prior."

## Slide 8 — H3: p=0.05 Is the Sweet Spot for Prediction (target 70s, cumulative 8:40)

**Opening line:** "Third — how much comms is enough?"

- Beats:
  - Lookahead prediction MSE flattens around p=0.05.
  - More comms beyond that buys negligible prediction accuracy.
  - "Useful design rule for bandwidth-constrained rovers: don't pay for what you can't use."

## Slide 9 — Past p=0.05, Even "Cheating" Doesn't Help (target 80s, cumulative 10:00)

**Opening line:** "Here's the actually interesting comparison once you put H1, H2, and H3 together."

- Beats:
  - At p=0.05 comms, the SA-trained Local+Lookahead agent (red line in the plots) lands at roughly the same fitness as the Global and Random agents — and those two get to read the full state directly, which from a POMDP standpoint is cheating.
  - So once an agent gets a 1-in-20 chance per timestep to correct its teammate model, SPF saturates. More information past that doesn't move the curve.
  - Lookahead is *necessary* to reach the ceiling, but the ceiling itself sits at SPF's reactive-control limit.
  - The next step is a controller that can *plan over* predicted futures — MCTS, MARL — not just sum current forces.
  - Bonus finding: lookahead + environment stochasticity unexpectedly helps escape local minima.

## Slide 10 — A C++ Engine as the Lasting Contribution (target 60s, cumulative 11:00)

**Opening line:** "Looking past the algorithm itself, the lasting contribution is the testbed."

- Beats:
  - Custom C++ environment, OpenMP, zero-copy PyTorch tensor sharing.
  - Real HiRISE imagery — not toy gridworlds.
  - Designed to support MCTS or MARL rollouts directly — that's how the SPF myopia gets fixed.
  - "This is what I'd point future students at."

> **10-minute cut:** if you skipped Slide 4, fine to keep Slide 10. Otherwise consider folding 10 into Slide 11 as a one-line bullet.

## Slide 11 — Takeaways (target 60s, cumulative 12:00)

**Opening line:** "Four lines to take away."

- Beats:
  - p=0.05 comms bounds prediction error.
  - At that comms level, local+lookahead matches even agents with full state access — SPF saturates whether the POMDP constraint is honored or not.
  - Lookahead + stochasticity helps escape local minima.
  - Roadmap: controllers that can plan over predicted futures (MCTS, MARL), global discovery rewards, finer terrain, real comms models.

## Slide 12 — Thank You (target 20s, cumulative 12:20)

**Opening line:** "Thanks — happy to take questions. For algorithm-design questions Timothy is the right person to email."

→ Q&A.

---

## Anticipated Q&A — with difficulty tags and safe-harbor phrasings

Joe — read these out loud once. The phrasings are deliberate.

### Q1 (HARD) — Why doesn't more information improve coverage past p=0.05?
> "You show p=0.05 comms gives near-perfect teammate prediction. But coverage doesn't keep climbing. What's missing?"

**Answer:** The cleanest way to see this is to compare the Local+Lookahead agent at p=0.05 against the Global and Random agents — which read the full state directly, effectively cheating from a POMDP standpoint. At p=0.05 those three sit at roughly the same coverage. So once an agent gets a 1-in-20 chance per timestep to correct its teammate model, SPF saturates: more information past that doesn't move the curve, even unlimited state access doesn't. Lookahead is *necessary* to reach that ceiling, but the ceiling itself sits at SPF's reactive-control limit — the action is a weighted sum of current forces, with no machinery to plan over predicted futures. That's why our future-work pointer is MCTS or MARL.

**Safe-harbor:** "Timothy's observation was that even cheating with global state doesn't beat p=0.05 Local+Lookahead — SPF saturates fast. The signal is there; it's the controller architecture that's the ceiling."

### Q2 (MEDIUM) — Is Gaussian noise really a fair proxy for orbital error?
> "Real HiRISE errors aren't Gaussian — there's shadow, calibration drift, sand-vs-rock ambiguity. Is your noise model realistic?"

**Answer:** Honestly, no — it's a controlled simplification chosen for repeatability. Real orbital DTM errors are multi-modal and structured. We used Gaussian perturbations to isolate the *effect* of mismatch in a clean experiment. The qualitative finding — that lookahead amplifies prior-map error — would likely persist under more realistic noise distributions, but the magnitudes could shift. We call this out as a limitation. The C++ engine is designed to accept arbitrary noise distributions, so it's a natural follow-up.

**Safe-harbor:** "It's a simplification for experimental control; real error distributions could behave differently, and that's a direction we flag."

### Q3 (MEDIUM) — Why does lookahead help deterministic policies but hurt stochastic ones?
> "Can you give intuition for the H1 asymmetry?"

**Answer:** Prediction error compounds. With a deterministic policy, agents move exactly as the simulated model expects, so lookahead stays accurate. Inject noise and each perturbation propagates — a random-walk-style divergence grows faster than actual traversal distance. Within a few steps your mental model of where a teammate will be diverges from reality. Sparse communication acts as a periodic *reset* — even one broadcast every 20 steps re-anchors the model. Without that reset, lookahead under noisy policies is worse than no lookahead at all.

**Safe-harbor:** "Prediction error compounds over lookahead steps; Timothy's analysis shows sparse communication is a practical fix."

### Q4 (EASY) — What's your SOTA baseline?
> "Are you comparing against any state-of-the-art MARL or planning algorithms?"

**Answer:** Deliberately not — this is a workshop paper that *establishes* a benchmark rather than claiming to beat one. We compare variants of SPF itself: Global vs Local vs Random initialization, with and without lookahead, across communication levels. The point is to characterize the interactions of lookahead, comms, and prior mismatch on a clean baseline. MCTS and MARL comparisons are explicitly listed as next steps, and the C++ engine is designed to support them via zero-copy rollouts.

**Safe-harbor:** "We're not claiming SPF is optimal — we're characterizing its behavior so future work has a baseline to improve on."

### Q5 (HARD) — How does p=0.05 map to real comms hardware?
> "What's the latency and bandwidth implication?"

**Answer:** The comms model in the paper is intentionally minimal: instantaneous, probabilistic broadcasts of (x, y, alive). Bandwidth is essentially nothing — the message is three values. Latency is *not* modeled. So p=0.05 means roughly one broadcast every 20 simulation steps. At a 1 Hz control rate that's about every 20 seconds; at higher control rates much faster. The honest answer is that the real constraint we're modeling is *when rovers can exchange information*, not the medium. A realistic comms model with latency and dropouts would extend this naturally and is a clear next step.

**Safe-harbor:** "We modeled it as an idealized probabilistic synchronization, not a detailed channel — adding latency and bandwidth is future work."

---

## Defensive talking points (for the unexpected technical drill-down)

1. **"Lookahead alone isn't enough — sparse communication is a practical necessity."**
   Concrete and actionable for mission designers: if you're using lookahead on resource-constrained rovers, you need periodic synchronization, even infrequent.

2. **"SPF saturates fast — at p=0.05 comms, local+lookahead matches even agents with full state access."**
   This isn't a flaw of SPF — it's a clean diagnosis: the controller can't turn additional information into better coverage. Points to MCTS or MARL as the next architectural step.

3. **"The C++ engine is the gift that keeps giving."**
   A lightweight, parallelized testbed on real planetary terrain. Even if SPF turns out to be the wrong final algorithm, this is reusable infrastructure for the community.
