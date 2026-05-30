# RaD-AI Elevator Pitch — SAD-RL (3 min)

- **Talk:** Inverting Explainability — a 3-minute pitch for SAD-RL
- **Length:** 3 minutes, no Q&A
- **Delivery:** remote (video). **First** AAMAS-week talk; the main-track SAD-RL session comes later in the week.
- **Presenter:** Joe Shymanski (first author)
- **Slides:** 4
- **Core message:** Use the same surrogate that explains a policy to attack it during training; the result is a non-monotonic Pareto frontier with a usable sweet spot at intermediate λ.

**Pacing budget:** ~180 sec total. Tight — rehearse to time.

---

## Slide 1 — Title (target 25s, cumulative 0:25)

**Opening line:** "Hi, I'm Joe Shymanski — three minutes on Surrogate-Augmented Deception in RL, the main-track paper."

- Name yourself, co-authors briefly (one breath), point to the main-track talk.

→ Click.

## Slide 2 — One Idea, One Equation (target 60s, cumulative 1:25)

**Opening line:** "Here is the entire idea. Explainable RL fits a small surrogate to *interpret* a policy. We fit the same kind of surrogate to *train against* the policy."

- Beats:
  - Walk the equation in one sentence: λ trades task reward against being-hard-to-predict.
  - "When λ is zero, you get standard RL. When λ is one, you get pure opacity."
  - Point at the figure: surrogate enters the loop as adversary, not interpreter.
- No deep dive into A_e — keep it abstract.

## Slide 3 — The Result: A Non-Monotonic Sweet Spot (target 70s, cumulative 2:35)

**Opening line:** "This is the picture we want you to remember."

- Beats:
  - Each cluster is one λ; top-right is the goal — high win rate, high deception.
  - λ=0 lives in the wrong corner (effective but predictable).
  - λ=0.8 lands top-right — *both* effective and surrogate-resistant.
  - λ=1 collapses: agent fools the surrogate by failing the task.
  - "The frontier is non-monotonic. The middle of the dial beats both extremes."

## Slide 4 — Come to the Main-Track Talk (target 25s, cumulative 3:00)

**Opening line:** "Three quick things to take away."

- Beats:
  - Works in gridworld with DQN and continuous pursuit-evasion with PPO — domain-agnostic.
  - It's *strategy*, not noise — entropy-matched baseline fails.
  - Full talk in the AAMAS main session later this week — check the program.

→ End. No Q&A.

---

**Delivery tip:** If you're under time, expand Slide 2 (the architecture pointer); if you're over, drop the first bullet on Slide 4.
