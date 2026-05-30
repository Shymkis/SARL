# ALA — Unified Signed SARL Talk Script (modular)

- **Talk:** Controlling Policy Modelability via Surrogate-Augmented RL
- **Length:** 5–15 minutes (uncertain). This script is modular.
- **Delivery:** remote (video). **Second** AAMAS-week talk (RaD-AI workshop was earlier; AAMAS main-track SAD-RL session is later this week).
- **Presenter:** Joe Shymanski (first author)
- **Slides:** 12 (7 core + 5 extended)
- **Core message:** Unify deception and transparency in a single signed reward; evaluate under an adaptive adversary; observe non-monotonic robustness — intermediate λ beats both neutral and extreme.

## Time map

| Length | Stop after slide | Body time | Q&A budget |
|--------|------------------|-----------|------------|
| **5 min (tight)** | Slide 5 (skip 6, jump to 7 as 1-line wrap) | ~4:30 | 30 sec |
| **7 min** | Slide 7 (core deck) | ~7:00 | none |
| **10 min** | Slide 10 (add depth ablation + joint view + mechanism) | ~10:00 | none, or trim slide 4 |
| **15 min** | Slide 12 (full deck) | ~11:15 | 3:45 |

Cumulative times below assume the **15-minute path**; subtract slide times if cutting short.

**If 5 min:** keep slides 1, 3 (formulation), 5 (headline), 7 (takeaways) only — that's the absolute minimum coherent story.

---

## Slide 1 — Title (target 25s, cumulative 0:25)

**Opening line:** "Hi, I'm Joe Shymanski from the University of Tulsa. The paper is on controlling policy modelability — unifying deception and transparency under one knob, and then stress-testing it."

→ Click.

## Slide 2 — One Spectrum, Not Two Literatures (target 60s, cumulative 1:25)

**Opening line:** "Two communities have been chasing related questions in opposite directions."

- Beats:
  - Legibility/predictability research: agents easier to model for cooperation.
  - Deception/opacity research: agents harder to model for adversarial settings.
  - Treated separately — different baselines, different metrics.
  - This work: one signed knob, stress-tested under an adversary that learns *during* evaluation.

## Slide 3 — Unified SARL: One Signed Knob (target 70s, cumulative 2:35)

**Opening line:** "Here's the unified reward."

- Beats:
  - Walk the equation: `(1 - |λ|) P + λ (2A - 1)`.
  - P in ±1, A in [0,1], λ in [-1, 1]. R stays bounded.
  - λ negative = SAD (deception). λ positive = SAT (transparency). λ=0 = standard RL.
  - "Two ends of one dial — direct comparisons replace cross-paper apples-to-oranges."

## Slide 4 — The Methodological Contribution: Adaptive Evaluation (target 70s, cumulative 3:45)

**Opening line:** "The second contribution is methodological — how we evaluate."

- Beats:
  - Training-time surrogate is periodically retrained on accumulated agent experience (SAD-RL style).
  - Evaluation-time surrogate retrains every 10 episodes on a 500-episode rolling window — *and* intervenes based on predictions.
  - Captures co-adaptation that static metrics miss.
  - Setup line: depth-4 DT, DQN, 7 λ values, 5 seeds, 750 train / 1000 eval.

## Slide 5 — The Headline: Non-Monotonic Robustness (target 75s, cumulative 5:00)

- The headline. Slow down.

**Opening line:** "Here's the result that motivated everything."

- Beats:
  - Mild SAD (λ=-0.5) → 27.8% goal rate.
  - Neutral (λ=0) → 18.0%.
  - Mild SAT (λ=+0.5) → 24.2%.
  - Extreme SAT (λ=+1.0) → 0.8% — *near total collapse*.
  - The curve is non-monotonic on *both* sides. Both mild values beat neutral.
  - "Maximal transparency under an adaptive adversary is a disaster."

## Slide 6 — Transparency Is Latent Until Retraining Starts (target 70s, cumulative 6:10)

**Opening line:** "Worse — training metrics gave us no warning."

- Beats:
  - Training surrogate accuracy is flat across λ at ~45-47%.
  - But adaptive-time accuracy climbs to ~84% (CI ±12) at λ=1.
  - The exploitability blow-up only appears *after* the adversary starts retraining.
  - "Interpretability-aware objectives have to be evaluated under dynamic pressure. Static numbers lie."

## Slide 7 — Takeaways (target 50s, cumulative 7:00)

**Opening line:** "Four points to take away."

- Beats:
  - Single signed objective unifies deception and transparency.
  - Non-monotonic robustness — intermediate λ wins.
  - Training metrics mislead.
  - Open: continuous control, richer surrogates, dynamic λ.
- Cue: "If we have time, I'll go a bit deeper. Otherwise I'm happy to take questions now."

> **5-minute cut ends here.** Take Q&A.

---

## Slide 8 — Depth Ablation: Shallow vs. Deep Surrogates (target 60s, cumulative 8:00)

**Opening line:** "First worry: is the robustness curve an artifact of which surrogate we picked?"

- Beats:
  - Three depths: 2, 4, 8.
  - DT-d2 too shallow — undersells SAT, oversells SAD.
  - DT-d8 too deep — opposite.
  - DT-d4 is in the middle and captures both trends. That's why it's our main config.
  - The non-monotonic shape is preserved.

## Slide 9 — Joint View: Where Train and Test Diverge (target 55s, cumulative 8:55)

**Opening line:** "If you overlay training and adaptive-eval numbers on a dual axis, you see *where* the gap opens."

- Beats:
  - Training peaks at neutral.
  - Adaptive eval is non-monotonic.
  - Gap widens where the dial is most aggressive — training optimism is least reliable at the extremes.

## Slide 10 — Why Intermediate λ Wins Under Retraining (target 65s, cumulative 10:00)

**Opening line:** "A descriptive intuition for *why* the middle wins."

- Beats:
  - Penalizing accuracy forces policies onto feature combinations shallow trees can't split.
  - The adversary fits eventually — but inherent opacity creates a phase where it's wrong at chokepoints.
  - Rewarding accuracy collapses policies to single-feature heuristics the adversary picks up almost instantly.
  - Intermediate λ balances learnability against robustness.
  - Caveat: this is intuition from the data, not a formal result.

> **10-minute cut ends here.** Take Q&A.

---

## Slide 11 — What This Enables (target 60s, cumulative 11:00)

**Opening line:** "What does this enable?"

- Beats:
  - Direct: continuous control, surrogate diversity, more seeds.
  - Architectural: role-conditioned λ for friend-vs-foe, auxiliary heads to dodge the reward confound entirely, curriculum or meta-learned λ.

## Slide 12 — Thank You (target 15s, cumulative 11:15)

**Opening line:** "Thanks — happy to take questions."

→ Q&A.

---

## Anticipated Q&A

### Q1 — Why does intermediate λ outperform extremes under retraining?
> "What's the actual mechanism?"

**Answer:** See slide 10 — descriptive, not formal. Penalizing surrogate accuracy forces policies onto feature combinations a shallow tree can't easily split. Under retraining the adversary eventually fits some of that, but you get a phase where predictions are right at non-critical decisions and wrong at chokepoints. Pushing the dial all the way to transparency collapses policies to single-feature heuristics the adversary picks up immediately. The middle of the dial balances learnability against robustness. Formalizing this in the surrogate-policy spectral sense is open work.

### Q2 — Is the λ=1 collapse just a "bad design choice"?
> "λ=1 has no task signal in your formulation, of course it fails — isn't that an artifact?"

**Answer:** The collapse is by construction *at training time* — at λ=1 the reward is purely surrogate accuracy. The interesting result isn't that λ=1 fails; it's that **mild** transparency at λ=+0.5, which has plenty of task signal, also degrades sharply under the adaptive adversary even though training-time numbers look healthy. That mild-transparency degradation is the actual surprise. The λ=1 column is in the table as a behavioral anchor, not as a recommended operating point. Auxiliary-head implementations (slide 11) are one way to remove the confound entirely.

### Q3 — How would this hold up against a richer opponent?
> "Your adversary just retrains a tree. What if it does recursive reasoning, joint policy adaptation, or information-disclosure design?"

**Answer:** Honest answer: this is proof-of-concept. The adaptive retraining is the *minimum* sophistication above static. Stronger opponents — recursive reasoning, strategic disclosure, joint model-strategy adaptation — could amplify these effects or expose new structure. The depth ablation (slide 8) gives us some confidence the qualitative shape is not an artifact of *this* surrogate. Richer adversaries are the next experimental step, and the unified signed formulation gives us a single framework to evaluate them in.
