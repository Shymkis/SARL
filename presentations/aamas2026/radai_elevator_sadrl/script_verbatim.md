# RaD-AI Elevator Pitch — Verbatim Script

**Paper this teases:** *Surrogate-Augmented Deception in Reinforcement Learning (SAD-RL)*, AAMAS 2026 main track
**Authors:** Joe Shymanski, Scott Nivison (Air Force Research Laboratory), Sandip Sen
**Length when read aloud at a normal pace:** approximately 3 minutes
**Slides:** 4

---

## Notes for the reader

- This is a three-minute teaser pitch — there is no Q&A.
- One sentence of stand-in framing at the start is welcome (for example: *"Joe Shymanski is too ill to attend; I'll read his three-minute pitch on his behalf."*).
- Pronunciation notes: **SAD-RL** is read "sad-R-L." **lambda** is the Greek letter λ. The reward equation appears on slide 2; read it carefully — full text is provided below.

---

## [SLIDE 1 — Title]

Hi everyone. The pitch is for the AAMAS main-track paper called *Surrogate-Augmented Deception in Reinforcement Learning*, or SAD-RL for short. It's joint work by Joe Shymanski at the University of Tulsa, Scott Nivison at the Air Force Research Laboratory, and Sandip Sen at Tulsa.

The headline is in the title: we *invert* the usual goal of explainable reinforcement learning. Three minutes.

---

## [SLIDE 2 — One Idea, One Equation]

Here's the entire idea.

Explainable RL fits a small surrogate model to a policy so the policy becomes interpretable to humans. We fit the same kind of surrogate, but with the opposite goal. We train against it. Whenever the surrogate predicts the agent's action well, the agent is penalized. So the agent learns to defy modeling.

The reward equation on the right says: R-final equals one minus lambda times the task reward, plus lambda times one minus two times the surrogate accuracy A — all multiplied by the time-to-completion factor. A single scalar, lambda between zero and one, trades task performance against surrogate-resistance.

Interpretability tools become adversarial training instruments. The deception emerges implicitly from one scalar pressure. There is no hand-crafted deception objective.

---

## [SLIDE 3 — The Result: A Non-Monotonic Sweet Spot]

This is the picture to remember.

Each colored cluster is one lambda value, plotted on win rate versus how easily the surrogate can model the agent. The desirable corner is top-right — high task success and high opacity.

Lambda equals zero sits in the wrong corner. The agent is effective but predictable. Lambda equals one — pushing the opacity dial all the way to the wall — collapses: the agent fools the surrogate by failing the task. But lambda equals 0.8, in the middle of the dial, lands top-right: high win rate *and* surrogate-resistant.

The headline is the non-monotonicity. The middle of the dial beats both extremes. In the gridworld domain the sweet spot is around lambda 0.8. In continuous pursuit-evasion it's around 0.5. Maximal deception is not optimal.

---

## [SLIDE 4 — Come to the Main-Track Talk]

Three quick reasons to come to the full talk.

The framework is domain-agnostic. It works in a discrete gridworld with DQN and in continuous pursuit-evasion with PPO.

It is strategy, not noise. We ran an entropy-matched baseline that injects random action noise to match policy entropy, and it fails to reproduce the deception. So this is structured opacity, not stochasticity.

It is policy-agnostic. Any episodic loop works.

The full talk is at the AAMAS main session on Wednesday, ten forty-five AM to twelve-thirty PM, in the LEARN 7 session — Social, Evolutionary and Swarm Learning — in room Hermes.

You can reach Joe at `joe-shymanski@utulsa.edu`. Thanks.
