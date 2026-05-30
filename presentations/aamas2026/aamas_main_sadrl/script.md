# AAMAS 2026 Main Track — SAD-RL Talk Script

- **Talk:** Surrogate-Augmented Deception in Reinforcement Learning (SAD-RL)
- **Length:** 10–12 minutes + Q&A
- **Delivery:** remote (video). Avoid "find me at...", "come up and talk after"; this is the **fourth and final** AAMAS-week talk (order: RaD-AI workshop → ALA → MASSpace → this one).
- **Presenter:** Joe Shymanski (first author)
- **Slides:** 12
- **Core message:** Inverting explainability (using the surrogate as adversary, not interpreter) lets us train RL agents that are simultaneously task-effective and hard to model — and the sweet spot is *intermediate* λ, not maximal.

**Pacing budget:** ~670 sec for the talk body, leaving 2–3 min for Q&A in a 12-min slot.

---

## Slide 1 — Title (target 25s, cumulative 0:25)

- Identify yourself, co-authors (give Scott credit at AFRL Eglin, Sandip as advisor).
- One sentence on the topic.

**Opening line:** "Thanks — I'm Joe Shymanski from the University of Tulsa, and I'll spend the next ten minutes on Surrogate-Augmented Deception in RL, joint work with Scott Nivison at the Air Force Research Lab and my advisor Sandip Sen."

→ Click to next.

## Slide 2 — Predictability Is a Liability (target 50s, cumulative 1:15)

- Frame the problem in one image: an observer that blocks the path it predicts.
- Avoid jargon; "decision rules become learnable" is the only technical phrase needed.

**Opening line:** "Reinforcement learning finds strong policies, but those policies have learnable structure — and in adversarial domains that structure is a liability."

- Talking points:
  - Defender that always reacts the same way is bypassed once the pattern is read.
  - Cybersecurity, robotics, negotiation — the agent must be both competent *and* hard to model.
  - This talk turns "hard to model" into a first-class training objective.

## Slide 3 — The Reframe: Invert Explainability (target 60s, cumulative 2:15)

- The conceptual punchline. Slow down here.

**Opening line:** "Our reframe is one sentence: take the same surrogate model that explainable-RL uses to interpret a policy — and train *against* it instead."

- Walk through the two blocks: XRL fits a surrogate to understand → SAD-RL fits one to oppose.
- Emphasize: deception is *not* hand-crafted, it emerges from one scalar pressure.
- Note: works with DQN, PPO, anything episodic. Domain- and algorithm-agnostic.

## Slide 4 — SAD-RL Training Loop (target 70s, cumulative 3:25)

- Walk the figure: blue loop = standard RL; red box = adversary; green dotted = our addition.

**Opening line:** "Here's the loop. The only thing that changes from standard RL is the green dotted region — after each episode, we fit a small surrogate to the (state, action) trajectory, score it on a held-out split, and that score becomes part of the reward."

- Beats: collect rollout → split → fit → evaluate → reward → policy update.
- "The surrogate trains *asynchronously* — it never interferes with action selection."

## Slide 5 — The Reward (target 75s, cumulative 4:40)

- The equation is the heart of the paper. Walk it left-to-right.

**Opening line:** "One equation summarizes the method."

- Beats:
  - `(1-λ) R_task` = task reward, linearly downweighted.
  - `λ(1 - 2A_e)` = deception term: surrogate accuracy at 0.5 is neutral, below 0.5 is rewarded, above 0.5 is penalized.
  - `(H - T_e)` factor: early termination scales the whole thing up, so deception that *also* succeeds quickly is doubly rewarded.
  - `A_e` is ε-tolerant — fair across discrete and continuous action spaces.
- "One knob — λ between zero and one — and the same code runs in both domains."

## Slide 6 — Adversarial Grid World: Tuning λ (target 70s, cumulative 5:50)

- Three subplots; don't try to explain all three line-by-line. Pick the trade-off panel on the right.

**Opening line:** "Adversarial Grid World: a 10-by-10 navigation task. We trained nine DQNs across the λ spectrum, all with the same depth-3 decision-tree surrogate."

- Beats:
  - Goal rate stays above 75% through λ ≈ 0.85, then collapses past 0.9 — the surrogate pressure is tolerable until the knob is pushed past about 0.85.
  - Deception climbs steadily as λ grows.
  - Right panel: this is a Pareto frontier, not a linear trade-off.

## Slide 7 — Modes of Behavior Across λ (target 60s, cumulative 6:50)

- Quadrant-bar chart. The "green" bars are what we care about.

**Opening line:** "If we categorize each episode by whether the agent succeeded and whether it fooled the surrogate, an interesting pattern shows up."

- Beats:
  - λ=0: mostly yellow — high success, low deception (good but predictable).
  - λ=0.8: the green slice peaks — good *and* deceptive episodes dominate.
  - λ=1.0: agent starts winning by *failing* — over-deception. Real cost of pushing the knob to the wall.

## Slide 8 — Sharks and Minnows: Strategy Emerges (target 75s, cumulative 8:05)

- The visual punchline of the paper.

**Opening line:** "Sharks and Minnows is a continuous 2D pursuit-evasion task with PPO and a regression-tree surrogate. Here's what the agent actually learns."

- Beats:
  - Left: baseline minnow takes the straight dash to the goal — fast, but the shark can predict the path.
  - Right: SAD-RL minnow at λ=0.5 makes a sinusoidal lure — feints inward, draws the shark, then peels off to the goal.
  - This is learned, not scripted. And it's not specific to the gridworld.

## Slide 9 — The Performance--Opacity Frontier (target 65s, cumulative 9:10)

- The headline finding. Hold on this slide.

**Opening line:** "When we plot win rate against deception score across the late training episodes, this is the picture."

- Beats:
  - Each ellipse is one λ value. Top-right is the win.
  - λ=0.5 lands top-right in SaM. λ=0.8 was the analogous sweet spot in AGW.
  - The frontier is *non-monotonic* — both extremes are worse than the middle.
  - "If you take one slide away, take this one: the right answer isn't maximal deception."

## Slide 10 — Opacity ≠ Randomness (target 55s, cumulative 10:05)

- Defensive slide — this is the question the audience is about to ask.

**Opening line:** "The natural worry is: is this just noise? We checked."

- Beats:
  - Within a fixed λ, entropy and deception barely correlate (|ρ| < 0.17).
  - Entropy-matched baseline (Gaussian action noise) fails to achieve comparable deception.
  - Partial correlation controlling for λ: ρ ≈ 0.017, p > 0.8.
  - Conclusion: the policy learned *structure*, not stochasticity.

## Slide 11 — Discussion and What's Next (target 50s, cumulative 10:55)

- Don't oversell; pointer to the ALA paper for the adaptive-adversary story.

**Opening line:** "To wrap up: we've shown one knob is enough to induce structured, emergent deception in both discrete and continuous control."

- Beats:
  - Open: adaptive adversaries, surrogate diversity, co-evolutionary pursuit-evasion, auto-tuning λ.
  - "Our ALA paper earlier this week extends this to the signed λ ∈ [-1, 1] case and adds an adaptive opponent."

## Slide 12 — Thank You (target 15s, cumulative 11:10)

- Land the runway. Stop the timer.

**Opening line:** "Thanks — I'm happy to take questions."

→ Q&A starts here.

---

## Anticipated Q&A

### Q1 (most likely) — Reward confound at λ=1
> "When λ=1, you're rewarding the agent for *failing* if the surrogate is more than 50% accurate. Isn't that just a broken design?"

**Answer:** It's intentional, not broken. At λ=1 the explicit task term vanishes by construction — though the (H − T_e) multiplier still ties the reward to early termination, so task structure isn't *fully* removed; only the explicit task reward. Either way, that's the *extreme* of the spectrum, included as an upper anchor, not a recommended operating point. The fact that the curve is non-monotonic *is* the contribution: it tells you not to use λ=1 in practice, and gives you a principled way to pick something in the middle. Auto-tuning λ is open work.

### Q2 — Why not compare against RARL or adversarial training baselines?
> "Pinto et al.'s RARL trains against an adaptive co-player. Why no head-to-head?"

**Answer:** Two reasons. First, threat model: RARL assumes an embodied adversary that physically perturbs the environment; SAD-RL assumes an observer that *infers* policy structure. Different mechanism, different attack surface. Second, this paper isolates the surrogate pressure as the causal variable — we run an entropy-matched baseline to rule out "it's just noise," which is the more directly comparable null. The fully adaptive co-evolutionary story is in our follow-up ALA paper, which I presented earlier this week.

### Q3 — Will this generalize beyond AGW and SaM?
> "Both your domains are 2D. Does it scale to high-dimensional, partially observable, or neural-surrogate settings?"

**Answer:** Two honest answers. (1) The method itself is policy- and surrogate-agnostic — nothing in the formulation cares about state dimensionality. (2) That said, we deliberately used shallow trees here to isolate causal effects; deeper or neural surrogates might shift the dynamics, and we haven't validated on POMDPs. Our roadmap explicitly includes surrogate diversity (forests, SHAP, neural predictors) and richer domains. This paper is foundational, not the last word.
