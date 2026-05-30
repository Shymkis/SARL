# RaD-AI Workshop — Verbatim Script

**Paper:** *Controllable Opacity in Reinforcement Learning: Governing When Transparency Should Yield to Strategy*
**Authors:** Joe Shymanski and Sandip Sen, The University of Tulsa
**Length when read aloud at a normal pace:** approximately 9 minutes
**Slides:** 9 (advance manually with the PDF; one slide per labeled section below)

---

## Notes for the reader

- This script is meant to be read verbatim. Every section below corresponds to one slide; advance the slide PDF as you reach each `[SLIDE N]` heading.
- The first-person voice is Joe Shymanski's. The natural framing is to open with one sentence noting that Joe couldn't be present — for example: *"Joe Shymanski is unfortunately unwell and asked me to read his talk on his behalf. I'll do my best."*
- Pronunciation notes: **lambda** is the Greek letter λ. **SARL** is pronounced like the name "Sarl" (one syllable). **SAD-RL** is read as "sad-R-L."
- If audience members ask questions, please defer them to Joe by email (`joe-shymanski@utulsa.edu`); Joe is available to answer over email afterward.

---

## [SLIDE 1 — Title]

Good evening, everyone. The talk is *Controllable Opacity in Reinforcement Learning: Governing When Transparency Should Yield to Strategy*. The work is by Joe Shymanski and Sandip Sen at the University of Tulsa.

This is a position paper. There are no new algorithms or experimental results. What we want to argue is that the way the reinforcement-learning community treats transparency and opacity is incomplete, and that there's a useful governance-oriented alternative.

I'll spend about eight to nine minutes on this, and then we can take questions.

---

## [SLIDE 2 — The Transparency Dichotomy Is Incomplete]

The default framing in reinforcement-learning research treats transparency as inherently good and opacity as inherently adversarial. Explainable RL wants policies to be legible. Deception research treats opacity as a threat. Both are reasonable positions on their own, but once you look at real deployments, both halves of that dichotomy break down.

A single agent often needs to be transparent to some observers and opaque to others at the same time. Consider a defender in a security setting. It needs to be auditable by its regulators, legible to its teammates, and hard to model for its attackers. That's three different transparency settings, simultaneously, with respect to three different observers.

Or consider refusal policies in human-AI interaction. We want a care robot to be able to refuse unsafe instructions. But if the rules it uses to refuse are fully modelable by an outside observer, then those rules become attack surface. So you need refusals that are auditable without being reverse-engineerable. Those are two distinct properties.

And full disclosure can actively destabilize cooperation. There is well-known work in information design and game theory showing that when two parties have only partially aligned interests, perfect disclosure can destroy mutually beneficial equilibria. Transparency is not neutral revelation. It reshapes incentives.

So our position is that modelability should be calibrated, not maximized or minimized. The question to ask isn't *should AI be transparent*. It's a governance question: transparent to whom, under what role, subject to what oversight.

---

## [SLIDE 3 — When Universal Transparency Backfires]

The paper goes through six cases where universal transparency causes problems. Three of those are on the slide.

The first is appropriate non-compliance. We want agents that can refuse unsafe instructions. But if their refusal thresholds are fully modelable, those thresholds become gameable. Selective opacity preserves auditability without enabling exploitation.

The second is cheap-talk equilibrium collapse. This is a result from information design and Bayesian persuasion. When two parties have partially aligned interests, certain disclosures destroy equilibria that benefit both of them. Full transparency is not always Pareto-improving.

The third is the classic Goodhart problem. When evaluation criteria are fully transparent, optimization pressure shifts to gaming the proxy rather than achieving the goal.

There are three more cases in the paper that we are skipping for time. They are: coordination under risk asymmetry, strategic opacity in adversarial defense, and institutional risk cascades.

---

## [SLIDE 4 — SARL: Modelability as a Tunable Parameter]

For audience members who haven't seen the empirical work this position builds on, here is the technical hook in one slide.

Surrogate-Augmented Reinforcement Learning — SARL — embeds a small interpretable surrogate of the policy directly into the training loop. The reward is shaped by a single signed parameter, lambda, that takes values between negative one and positive one.

When lambda is negative, the agent is rewarded for being hard to model. That's the deception side. When lambda is zero, you get standard task-only reinforcement learning. When lambda is positive, the agent is rewarded for being easy to model. That's the transparency side.

The figure on the right shows how the reward surface changes across that spectrum.

The point isn't the specific algorithm. The point is that modelability becomes an explicit design variable rather than an accidental side-effect of training. Once it's a knob, you can start asking the governance questions about who turns it.

---

## [SLIDE 5 — Opacity Is Contextual, Not Categorical]

If modelability is a knob, then the right questions to ask change.

Transparent to whom? Different observers — regulators, partners, adversaries — can be granted different levels of inferential access to the same policy.

Under what role? The same agent might be transparent in one role and opaque in another. A peer agent might be transparent. An adversary should not be.

Subject to what oversight? Who holds the dial accountable, and how?

The framing shift here is from moral property to relational design variable. *Should AI be transparent* is the wrong question. *Who governs the dial* is the right one. Both extremes — fully transparent and fully opaque — are policy choices that demand justification.

---

## [SLIDE 6 — Five Governance Mechanisms]

The paper proposes five concrete governance mechanisms. They are institutional, not algorithmic.

First, **modelability budgets**. Cap the cumulative predictive advantage an observer can extract from a policy, by direct analogy with differential-privacy budgets. Once the budget is exhausted, the policy refreshes or rotates.

Second, **role-based lambda assignment**, which we call least-modelability privilege. Different roles get different modelability privileges. A defender in a Stackelberg game legitimately needs opacity. An attacker should not be granted it. This requires institutions to formally define and audit roles.

Third, **adaptive lambda under oversight**, which we describe as runtime assurance. The controller can tune lambda during deployment, but only within certified bounds enforced by an architecturally separate supervisor. This borrows directly from safety-critical autonomy.

Fourth, **transparency thresholds in safety-critical systems**. Some domains carry a mandatory legibility floor regardless of strategic incentives.

Fifth, **auditability and accountability artifacts**. Logged lambda values, surrogate documentation, retrievable compliance evidence — so the dial settings themselves are accountable.

These five are mechanisms, not policies. How to operationalize them concretely is open research, and we would welcome collaborators on that.

---

## [SLIDE 7 — Dual-Use, Named Directly]

We don't want to hand-wave on the obvious concern. Controllable opacity is dual-use by construction. The same dial that lets a defender resist exploitation also lets a malicious actor conceal harmful behavior, manipulate humans through selective disclosure, or evade oversight.

Our position is not that opacity is safe by default. It's that the dial already exists. It is implicit in any sufficiently capable reinforcement-learning system. Pretending otherwise leaves it ungoverned.

The response we want is not denial of the capability. It's institutional structure that constrains its use. This is the same pattern that applies to encryption, to security research, and to dual-use AI capabilities generally. Capabilities that enable robustness can enable misuse. The response is governance, not refusal.

---

## [SLIDE 8 — Takeaways]

Four lines to take away.

Modelability is tunable. One signed knob captures both deception and transparency.

Universal transparency is incomplete. It has documented failure modes in coordination, in privacy, in robustness, and in incentive design.

Treat opacity as a governed institutional resource: budgets, roles, runtime assurance, transparency floors, auditability.

Operationalizing those five mechanisms concretely is the next research agenda. We would like collaborators.

---

## [SLIDE 9 — Thank You]

Thank you. The empirical companion to this position paper is the Surrogate-Augmented Deception paper at the AAMAS main track on Wednesday, ten forty-five to twelve-thirty, in the LEARN 7 session, room Hermes.

Joe is happy to take questions by email at `joe-shymanski@utulsa.edu`. He apologizes again for not being able to present in person.
