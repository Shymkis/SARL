# AAMAS Main Track — Verbatim Script (10-minute recorded version)

**Paper:** *Surrogate-Augmented Deception in Reinforcement Learning (SAD-RL)*
**Authors:** Joe Shymanski (University of Tulsa), Scott Nivison (Air Force Research Laboratory), Sandip Sen (University of Tulsa)
**Target length when read at recorded pace (~125 wpm):** 10:00 exactly
**Slides:** 12

---

## Notes while recording

- Total word count is 1,251. At a deliberate 125 wpm this lands at 10:00. At a slightly snappier 130 wpm, it lands at 9:37 — useful safety margin.
- Recorded narration sounds best 10–20% slower than your live-presentation pace. Resist the urge to speed up.
- Pause briefly (about half a second) at every paragraph break. They're placed where the slide content shifts, so the pause gives the viewer a moment to read the next visual.
- Equations are written phonetically. Read them as written — do not try to vocalize the LaTeX.
- Two natural places to **trim ~10 seconds each** if you find you're over:
  - Slide 5 (Reward): drop the "deception term is zero when surrogate accuracy is 50%" sentence
  - Slide 6 (AGW): drop the "Left is goal rate over training, middle is surrogate accuracy" panel walkthrough
- One natural place to **add 10–15 seconds** if under: Slide 11 — expand the "open directions" list with brief mention of friend-or-foe role-conditioned lambda.

---

## [SLIDE 1 — Title]

Hi everyone. I'm Joe Shymanski from the University of Tulsa. The paper is *Surrogate-Augmented Deception in Reinforcement Learning*, or SAD-RL — joint work with Scott Nivison at the Air Force Research Lab and my advisor Sandip Sen. Ten minutes.

---

## [SLIDE 2 — Predictability Is a Liability]

Reinforcement learning finds strong policies. But the decision rules inside those policies are learnable. In adversarial settings, that's a liability.

A defender that always reacts the same way is bypassed the first time the pattern is read. A negotiation agent that's transparent about its reservation prices gets exploited.

The picture on the right is our gridworld test environment: an observer places obstacles in the agent's predicted path.

The point of this work is to treat *being-hard-to-model* as a first-class training objective — not just task competence, but strategic opacity.

---

## [SLIDE 3 — The Reframe: Invert Explainability]

Our reframe is a single sentence: take the same kind of surrogate model that explainable RL uses to *interpret* a policy, and train *against* it.

The conventional XRL pipeline fits a small interpretable model — typically a decision tree — to explain what a deep policy does. We fit the same kind of surrogate, but flip the goal. Whenever the surrogate predicts the agent's action well, the agent is penalized in its training reward. So the agent learns to behave in ways that defy modeling.

Interpretability tools become adversarial training instruments. Deception emerges implicitly from a single scalar pressure. There's no hand-crafted deception objective, no curriculum, no external adversary engaged in alternating optimization. One scalar.

---

## [SLIDE 4 — SAD-RL Training Loop]

Here's the loop. The blue components are standard reinforcement learning. The red component is the external adversary — whatever opponent the agent faces in deployment. The green dotted region is our addition: a static surrogate is refit on each episode's state-action pairs, and the surrogate's accuracy on a held-out validation split enters the reward.

Two things worth flagging. First, the surrogate is *static* in the sense that it doesn't co-adapt during training. We use a fresh surrogate fit per episode. Adaptive surrogate opponents are future work, and they're covered in our ALA paper from earlier this week.

Second, the surrogate trains asynchronously. It never interferes with the agent's action selection. The only thing it changes is the shaped reward.

---

## [SLIDE 5 — The Reward]

One equation summarizes the method.

R-final equals one minus lambda, times R-task, plus lambda times one minus two A-sub-e — all of that multiplied by H minus T-sub-e.

Breaking it down: the first bracket is a convex combination of task reward and a deception term. When lambda is zero, you get pure task reward. When lambda is one, you get pure surrogate-resistance. In between, you get a blend.

The deception term — one minus two A — is zero when surrogate accuracy is 50%, that is, random guessing, and is positive when the surrogate is worse than random, which is the agent's goal.

A is the surrogate's epsilon-tolerant accuracy on the validation split. Epsilon equals 0.5 for continuous actions, strict equality for discrete actions. So the metric is comparable across domains.

The H minus T-sub-e factor rewards early termination. One knob, two domains, the same code.

---

## [SLIDE 6 — Adversarial Grid World: Tuning λ]

Adversarial Grid World is a ten-by-ten navigation task. We trained nine DQN agents at lambda values from zero to one. Surrogate is a depth-three decision tree, refit every episode.

The plot has three panels. The left panel is goal rate over training episodes. The middle is the surrogate's accuracy over training. The right panel is the one to focus on — it's the trade-off frontier between task performance and deception.

Goal rate stays above 75 percent all the way through lambda 0.85, then collapses past 0.9. So the surrogate pressure doesn't destroy task performance until the dial is pushed very far. Meanwhile, deception climbs steadily as lambda grows.

The frontier is a Pareto curve, not a linear trade-off.

---

## [SLIDE 7 — Modes of Behavior Across λ]

If we categorize each episode by whether the agent succeeded *and* whether it fooled the surrogate, we get four quadrants. Green is good *and* deceptive. Yellow is good but predictable. Orange is bad but deceptive — fooling the surrogate by failing. Red is bad and predictable.

At lambda equals zero, episodes are mostly yellow — high success, low deception. Predictable.

At lambda equals 0.8, the green slice peaks. This is the sweet spot — good *and* deceptive episodes dominate.

At lambda equals one, the agent starts winning the deception game by failing the task. Orange dominates. That's the real cost of pushing the knob to the wall.

---

## [SLIDE 8 — Sharks and Minnows: Strategy Emerges]

Sharks and Minnows is a continuous two-D pursuit-evasion task. The agent — the minnow — is a PPO policy, using Dubins-vehicle motion. The surrogate is a depth-seven regression tree.

The two trajectory plots show what the agent actually learns. On the left, the baseline minnow at lambda zero takes the straight dash to the goal. Fast — but the shark predicts the path and intercepts.

On the right, the SAD-RL minnow at lambda 0.5 makes a sinusoidal lure pattern. It feints inward toward the shark, draws the shark in, then peels off and runs to the goal.

This is a learned strategy, not scripted. We didn't tell the agent to bait. The behavior emerges from the surrogate pressure. And critically, it emerges in *continuous* control — not just the gridworld.

---

## [SLIDE 9 — The Performance–Opacity Frontier]

When we plot win rate against the deception score across late-training episodes for each lambda, this is the picture.

Each ellipse is one lambda value. The desirable corner — top-right — is high win rate *and* high opacity.

Lambda equals zero sits bottom-right: effective but predictable. Lambda equals one sits bottom-left: ineffective but deceptive. The mid-range values cluster toward the top-right.

In Sharks and Minnows, lambda equals 0.5 reaches the highest deception while preserving baseline-comparable win rate. In the gridworld, lambda 0.8 was the equivalent sweet spot.

The headline finding is non-monotonicity. The middle of the dial beats both extremes. If you take one slide away from this talk, take this one: *maximal deception is not optimal.*

---

## [SLIDE 10 — Opacity ≠ Randomness]

The obvious objection to all of this is: maybe lambda is just inducing random behavior, and surrogate-resistance is a side effect of noise.

We checked.

Within fixed lambda, the Spearman correlation between policy entropy and deception is less than 0.17 in absolute value. Partial correlation controlling for lambda is 0.017, with p greater than 0.8 — essentially zero.

And we ran an entropy-matched baseline that injects Gaussian action noise to match the SAD-RL policy's entropy. It fails to achieve comparable deception.

So the opacity is structured, not random. The policy is learning a strategy, not a coin flip.

---

## [SLIDE 11 — Discussion and What's Next]

To wrap up.

We've shown that one knob is enough to induce structured, emergent deception in two very different domains — discrete navigation with DQN and continuous pursuit-evasion with PPO. The trade-off frontier is non-monotonic. There's a usable sweet spot in the middle of the dial.

Open directions include adaptive adversaries, which we cover in our ALA paper from earlier this week. Surrogate diversity — random forests, neural predictors, SHAP explanations. Co-evolutionary pursuit-evasion, where the opponent also trains. And auto-tuning of lambda via meta-learning.

The governance-side framing — when is opacity *appropriate* — is in our RaD-AI workshop paper, also earlier this week.

---

## [SLIDE 12 — Thank You]

Thank you. Code and preprint are linked from the paper. You can reach me at `joe-shymanski@utulsa.edu`. Happy to take questions in the live session if it's available.
