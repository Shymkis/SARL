# RaD-AI Workshop — Controllable Opacity Talk Script

- **Talk:** Controllable Opacity in RL: Governing When Transparency Should Yield to Strategy
- **Length:** 8–10 minutes + Q&A
- **Delivery:** remote (video). **First** AAMAS-week talk; the empirical SAD-RL main-track session is later this week.
- **Presenter:** Joe Shymanski (first author)
- **Slides:** 9
- **Core message:** Transparency and opacity are not moral absolutes; they are calibrated design variables. Treat modelability as an institutional resource governed by budgets, roles, runtime assurance, transparency floors, and audit artifacts.

**Pacing budget:** ~490 sec for the body (about 8 min), leaving 1–2 min for Q&A in a 10-min slot.

---

## Slide 1 — Title (target 25s, cumulative 0:25)

**Opening line:** "Hi, I'm Joe Shymanski from the University of Tulsa — this is a position paper with Sandip Sen on Controllable Opacity in RL."

- Quick: this is the *governance* companion to a main-track paper called SAD-RL. No new algorithms today — a framing.

→ Click.

## Slide 2 — The Transparency Dichotomy Is Incomplete (target 50s, cumulative 1:15)

**Opening line:** "The default framing in RL is that transparency is good and opacity is adversarial. We want to argue both halves are incomplete."

- Beats:
  - Real deployments need *different* transparency levels to *different* observers.
  - Refusal policies must be auditable without being reverse-engineerable — these aren't the same property.
  - The right question is governance, not morality.

## Slide 3 — When Universal Transparency Backfires (target 80s, cumulative 2:35)

- Dense slide. Don't read every line — pick one or two and tell a story.

**Opening line:** "Three quick examples — the paper has six."

- Beats:
  - **Non-compliance:** if a care-robot's refusal thresholds are fully modelable, an adversary games them. Selective opacity preserves audit without enabling exploit.
  - **Cheap talk:** information-design result — full disclosure can erase equilibria that benefited both parties when interests partly diverge.
  - **Metric gaming:** classic Goodhart. Transparent criteria invite gaming.
  - Mention briefly: coordination under risk asymmetry, adversarial defense, institutional risk cascades are also in the paper.

## Slide 4 — SARL: Modelability as a Tunable Parameter (target 65s, cumulative 3:40)

**Opening line:** "For audience members who didn't see the main-track paper: here's the technical hook in one slide."

- Beats:
  - SARL puts a small surrogate predictor inside the RL loop.
  - One signed knob, λ between minus one and plus one.
  - Negative λ = resist the surrogate (deception). Positive λ = encourage it (transparency). Zero = standard RL.
  - The picture: reward shape across the spectrum.
  - "Modelability becomes explicit, not emergent."

## Slide 5 — Opacity Is Contextual, Not Categorical (target 60s, cumulative 4:40)

**Opening line:** "If modelability is a knob, the question shifts."

- Beats:
  - To whom? Under what role? Subject to what oversight?
  - Different observers can be granted different inferential access.
  - The right question becomes "who governs the dial?" — not "should AI be transparent?"
  - Both extremes are policy choices that need justification.

## Slide 6 — Five Governance Mechanisms (target 90s, cumulative 6:10)

- Heaviest slide. Take your time.

**Opening line:** "Concretely, we propose five mechanisms. They're institutional, not algorithmic."

- Beats (one sentence each):
  - **Budgets** — cap how much predictive advantage an observer can extract. Differential-privacy analogy.
  - **Role-based λ** — defenders, auditors, attackers each get a principled λ. Least-modelability privilege.
  - **Runtime assurance** — adaptive λ allowed, but a *separate* supervisor enforces certified bounds.
  - **Transparency thresholds** — safety-critical systems carry a mandatory legibility floor.
  - **Auditability artifacts** — log every λ change, document surrogates, retrievable compliance evidence.
- Close: "These are mechanisms, not policies. Operationalizing them is open research."

## Slide 7 — Dual-Use, Named Directly (target 55s, cumulative 7:05)

- Defensive slide. The skeptical audience member needs to hear you say the misuse risks out loud.

**Opening line:** "We don't want to hand-wave on dual-use, so let's name it."

- Beats:
  - Concealment of harmful behavior; manipulative persuasion; evasion of oversight.
  - Our position is not "opacity is safe" — it's "the dial already exists; pretending otherwise leaves it ungoverned."
  - Same pattern as encryption, security research, dual-use AI capabilities generally.

## Slide 8 — Takeaways (target 50s, cumulative 7:55)

**Opening line:** "Four lines to take away."

- Beats:
  - Modelability is tunable.
  - Universal transparency has documented failure modes.
  - Treat opacity as a governed institutional resource.
  - Operationalization is open — we'd like collaborators in this room.

## Slide 9 — Thank You (target 15s, cumulative 8:10)

**Opening line:** "Thanks — I'll take questions."

→ Q&A starts.

---

## Anticipated Q&A

### Q1 — Adversarial gaming of λ itself
> "If λ is public or discoverable, won't adversaries learn to game it the same way they game any other policy parameter?"

**Answer:** That's exactly what mechanism three — runtime assurance — addresses. The principle is separation of concerns: the primary controller can tune λ within certified bounds, but an *independent* supervisory layer enforces those bounds. The adversary can observe behavior but not directly observe or manipulate the supervisor. This is the same architecture used in safety-critical autonomy (runtime assurance, simplex architectures). It doesn't make λ uncrackable; it makes gaming it *architecturally* expensive and auditable. Combined with mechanism one — budgets that cap cumulative leakage — the attack surface is structured rather than open.

### Q2 — Modelability monopolies and fairness
> "Doesn't this give whoever controls the λ dial an unfair strategic advantage over agents that can't tune theirs?"

**Answer:** That's exactly why mechanism two — role-based assignment — is in the proposal. Modelability requirements should be role-dependent, not universal. A defender in a Stackelberg game legitimately needs opacity; an attacker should not be allowed it. But this only works if institutions *define and audit roles*. Without role governance, you do get asymmetric advantage. The governance construct is the check — role assignment itself must be auditable and contestable. We don't claim this solves fairness; we claim it makes the fairness question concrete.

### Q3 — Isn't reverse engineering inevitable given enough observations?
> "A well-resourced adversary will reconstruct any policy over time. Doesn't that make opacity claims illusory?"

**Answer:** Partial truth, and one we acknowledge explicitly. Opacity here means *calibrated inferential advantage*, not cryptographic secrecy. As the empirical SAD-RL results show, negative λ raises the cost of reverse engineering — it doesn't eliminate it. Combined with budgets that trigger refresh cycles and runtime monitoring that detects probing, you can outpace reverse engineering structurally. The real protection isn't unbreakability — it's institutional structure that makes arbitrary opacity *expensive* and *detectable*. Privacy-by-design is complementary, not replaced.
