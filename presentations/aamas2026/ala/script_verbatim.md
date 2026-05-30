# ALA Workshop — Verbatim Script

**Paper:** *Controlling Policy Modelability via Surrogate-Augmented Reinforcement Learning*
**Authors:** Joe Shymanski and Sandip Sen, The University of Tulsa
**Length when read aloud at a normal pace:** approximately 12 minutes for the full deck; see flex guide below
**Slides:** 12 (slides 1–7 are the core deck; slides 8–12 are extensions)

---

## Notes for the reader

- This script is designed for a flexible-length slot. If the workshop has 5–7 minutes, read through `[SLIDE 7 — Takeaways]` and skip to the brief thank-you at the end. If the slot is 10 minutes, read through `[SLIDE 10]`. For the full 12–15 minutes, read everything.
- The first-person voice is Joe Shymanski's. A natural opening for a stand-in is: *"Joe Shymanski is unfortunately ill and asked me to read his talk on his behalf. The paper and slides are his."*
- Pronunciation notes: **lambda** is the Greek letter λ. **SARL** is pronounced like "Sarl" (one syllable). **SAD-RL** is "sad-R-L." **SAT-RL** is "sat-R-L." **DQN** is read letter-by-letter as "D-Q-N."
- For questions, please refer audience members to Joe by email (`joe-shymanski@utulsa.edu`); he is available for follow-up.

---

## [SLIDE 1 — Title]

Hello, everyone. The talk is *Controlling Policy Modelability via Surrogate-Augmented Reinforcement Learning*. It's joint work by Joe Shymanski and Sandip Sen at the University of Tulsa.

The work is about unifying two streams of research — predictability and deception — under a single signed parameter, and stress-testing the unified framework under an adversary that adapts during evaluation.

---

## [SLIDE 2 — One Spectrum, Not Two Literatures]

Two communities have been chasing related questions in opposite directions.

The predictability and legibility community wants reinforcement-learning agents that are easier to model so teammates can coordinate with them. That's a cooperative motivation.

The deception and opacity community wants agents that are harder to model for adversarial settings. That's a competitive motivation.

These have been treated as separate problems, with separate baselines and separate metrics. The image on the slide shows our test environment: a discrete ten-by-ten adversarial gridworld with an external observer that places obstacles in the agent's predicted path.

What this paper does is unify those two communities on one signed knob, and then test the unified framework under an adversary that retrains its surrogate during evaluation — a setting that static metrics miss.

---

## [SLIDE 3 — Unified SARL: One Signed Knob]

Here is the unified reward function.

R equals one minus the absolute value of lambda, times P — where P is the episode task performance, plus or minus one. Plus lambda times two A minus one, where A is the surrogate's accuracy on a held-out set.

Lambda takes values between negative one and positive one.

When lambda is negative, the agent is rewarded for resisting surrogate fidelity. That recovers prior work on Surrogate-Augmented Deception, or SAD-RL.

When lambda equals zero, the surrogate term drops out and we recover standard task optimization.

When lambda is positive, the agent is rewarded for matching the surrogate — encouraging transparency. We call this SAT-RL, for Surrogate-Augmented Transparency.

The reward stays bounded between negative one and positive one for every valid lambda, which keeps learning dynamics stable.

The contribution here is conceptual: deception and transparency become two ends of the same dial. Direct comparisons replace cross-paper apples-to-oranges, and the formulation sets up future work on modulating lambda during deployment.

---

## [SLIDE 4 — The Methodological Contribution: Adaptive Evaluation]

The second contribution is methodological — how we evaluate.

The training-time adversary is a surrogate that's periodically retrained on accumulated agent experience. That's familiar from prior SAD-RL work.

The evaluation-time adversary is what's new. We retrain the surrogate every ten episodes, on a rolling five-hundred-episode window of recent agent trajectories. And critically, the surrogate *intervenes* — it acts on its predictions, not just measures them. This captures co-adaptive dynamics that static metrics fundamentally cannot.

The why-this-matters: static training metrics can paint a flattering picture. The adversary you'll actually face learns. We measure exploitability under exactly that pressure.

For setup: we use a depth-four decision tree as the surrogate, a DQN agent on the gridworld, seven alignment values for lambda spanning the full signed spectrum, five random seeds, seven hundred fifty training episodes per run, and one thousand evaluation episodes.

---

## [SLIDE 5 — The Headline: Non-Monotonic Robustness]

Here is the headline result. Post-training goal rate under the adaptive adversary, averaged over five seeds, with 95-percent confidence intervals.

At lambda equals negative 0.5, the goal rate is 27.8 percent.

At lambda equals zero — the neutral baseline — it is only 18 percent.

At lambda equals positive 0.5, it's 24.2 percent.

At lambda equals positive 1, it collapses to less than one percent — specifically 0.8 percent.

Both mild deception and mild transparency outperform the neutral baseline under adaptive pressure. The curve is non-monotonic on both sides of zero.

There is a caveat: at lambda equal to plus or minus one, the task term vanishes by construction in the reward equation, so the lambda-equals-one collapse is partly an artifact of that. The real surprise is the milder degradation at lambda equals positive 0.5, which still has plenty of task signal.

---

## [SLIDE 6 — Transparency Is Latent Until Retraining Starts]

Worse than the non-monotonicity itself: training-time metrics gave us no warning of it.

The surrogate's accuracy at training time is flat across lambda, sitting around forty-five to forty-seven percent regardless of where the dial is set.

But the same surrogate's accuracy under adaptive retraining at evaluation time rises to roughly 84 percent at lambda equals positive one, with a confidence interval of plus or minus twelve.

So the exploitability blow-up only appears *after* the adversary starts retraining. The implication is that interpretability-aware objectives must be evaluated under dynamic pressure, not static. Static numbers lie about exploitability.

---

## [SLIDE 7 — Takeaways]

Four points to take away.

A single signed objective unifies deception and transparency on one knob.

Robustness under an adaptive adversary is non-monotonic. Intermediate lambda beats both neutral and extreme.

Training metrics can mislead. Evaluation must include co-adaptive pressure to detect exploitability that's latent in training-time numbers.

Open work: continuous control, richer surrogates beyond decision trees, and dynamic lambda scheduling — particularly for friend-versus-foe contexts.

> *(Reader: if the workshop slot is approximately 5–7 minutes, you can stop here and jump to the brief thank-you at the end. The next four slides extend the talk and are appropriate for a longer slot.)*

---

## [SLIDE 8 — Depth Ablation: Shallow vs. Deep Surrogates]

A natural first concern is whether the non-monotonic curve is an artifact of the specific surrogate we picked.

We ran the same experiment with decision trees of depth two, four, and eight. Depth two is too shallow — it cannot fit much, which structurally favors the deception side of the dial. Depth eight is too deep — it fits everything, which favors the transparency side. Depth four sits in the middle and captures both trends, which is why it's our main configuration.

Across all three depths, the qualitative non-monotonic shape of the robustness curve is preserved. Robustness is not an artifact of the chosen tree depth.

---

## [SLIDE 9 — Joint View: Where Train and Test Diverge]

Overlaying training and adaptive-evaluation numbers on a dual axis shows where the gap opens.

Training task performance peaks at neutral lambda. Adaptive-evaluation goal rate tells the non-monotonic story we just saw.

The gap between training and evaluation widens at extreme lambda values. Training-time optimism is least reliable exactly where the dial is most aggressive. That's a useful diagnostic.

---

## [SLIDE 10 — Why Intermediate Lambda Wins Under Retraining]

A descriptive intuition for why the middle of the dial wins under adaptive pressure.

Penalizing surrogate accuracy forces policies onto feature combinations that a shallow tree cannot easily split. Under retraining, the adversary eventually fits some of that structure. But you get a phase where predictions are correct at non-critical decisions and incorrect at chokepoints — which is exactly where the agent needs to dodge.

On the transparency side, rewarding surrogate accuracy collapses policies toward single-feature heuristics — like *sign of delta-x*. Those are exactly what a shallow tree fits almost immediately.

Intermediate lambda balances learnability against robustness. This is descriptive intuition from the data, not a formal result. Formalizing it is open work.

---

## [SLIDE 11 — What This Enables]

What this enables next.

On the direct extension side: continuous-control pursuit-evasion with the signed unified reward, broader surrogate diversity beyond decision trees, and more random seeds.

On the architectural side: role-conditioned lambda for friend-versus-foe interactions where the same agent should be opaque to adversaries and transparent to teammates; auxiliary-head implementations to dodge the task-confound problem at the lambda extremes; and curriculum or meta-learned lambda schedules.

---

## [SLIDE 12 — Thank You]

Thank you. Companion papers presented earlier this week are the *Controllable Opacity in RL* paper at the RaD-AI workshop, which is the governance-side framing, and the empirical *Surrogate-Augmented Deception in RL* paper at the AAMAS main track on Wednesday, ten forty-five to twelve-thirty in room Hermes.

For questions, please reach Joe at `joe-shymanski@utulsa.edu`. He apologizes again for not being able to present in person.
