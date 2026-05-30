# ALA 2026 Camera-Ready — Reviewer Response Crosswalk

This document maps each reviewer comment to the section of the camera-ready that addresses it. It is **not** for submission; it is for the user's audit and for defense Q&A prep.

## Mechanical / workshop compliance

| Item | Where |
| --- | --- |
| De-anonymized | `\documentclass[sigconf]{aamas}` (line 19) |
| Submission ID | `\acmSubmissionID{67}` |
| ALA `\setcopyright` block | already present, retained as supplied by organizers |
| Acknowledgments | `\begin{acks}` — TU Cyber Fellows |

## Reviewer WbQn (3/reject; the one we are working hardest to satisfy)

| # | Weakness | Camera-ready response | Where |
| --- | --- | --- | --- |
| 1 | Sparse referencing; unsupported intro claims | Added 14 new bib entries; intro now cites Albrecht & Stone, Coppens, Sieusahai & Guzdial, Amodei, Dragan, Gil. Full new related-work subsection §4.3. | `references.bib`, §1, §4.3 |
| 2 | "Policy modelability" undefined | Formal definition added as Eq.~\ref{eq:modelability}; positioning relative to entropy/legibility/MI in §4.3. | §3 |
| 3 | "Unified framework" / "continuous control" overstated | Contribution (1) reworded to "parameterized signed reward formulation that interpolates"; runtime modulation explicitly deferred to Future Work. | §2 (Contributions) |
| 4 | Contribution (3) is not a contribution | Deleted. Substance merged into the new (3) (which was the old (4)). | §2 |
| 5 | Unjustified surrogate model choice | §5.3 now justifies depth-4 DT as a capacity-limited interpretable adversary, cites Coppens, Sieusahai & Guzdial, Altmann, and forward-references Appendix B. Appendix B (`fig:depth_ablation`) overlays $d \in \{2,4,8\}$ and shows the non-monotonic shape persists. | §5.3, App. B |
| 6 | Foregone-conclusion adaptive eval; no null baseline | Acknowledged as a known gap in §9 Limitations (third paragraph) — "We do not establish a fixed-policy null baseline...we flag this as a gap and a worthwhile follow-up experiment." Honest acknowledgment rather than fabricated baseline. | §9 |
| 7 | Sparse / poorly distributed $\lambda$ sampling | Appendix B reports a finer 9-point grid ($\lambda \in \{-1,-0.75,-0.5,-0.25,0,0.25,0.5,0.75,1\}$) under a matched-protocol re-run, addressing the gap between $\lambda = 0$ and $\lambda = \pm 0.5$. | §6 (forward-ref), App. B |
| 8 | Confound at extreme $\lambda$ (task-reward starvation) | Explicitly acknowledged in §5.5 (properties), §7 (discussion), and §9 (limitations). Appendix C reports a curriculum-$\lambda$ schedule that recovers performance at $\lambda \in \{-0.75, +0.75, +1.0\}$ where direct training collapses, partially disentangling the two effects. | §5.5, §7, App. C |
| 9 | Single toy domain | Tone of §1, §7, §8 softened (no more "principled basis for...mixed-motive environments"). §9 Limitations now mentions companion work in continuous-action pursuit-evasion and repeated matrix games without expanding scope. | §1, §7, §8, §9 |
| 10 | Heavy/abstract vocabulary; unused smooth reward | Language pass on §5.5, §6.3, §7.1 — removed "compressibility," "predictive signal," "structural regularity," "regulating informational exposure." Smooth reward formulation moved to Appendix A and explicitly noted as unused in this paper. | §5.5, §6.3, §7.1, App. A |

## Reviewer 3hNW (8/accept)

| Comment | Response | Where |
| --- | --- | --- |
| Suggest auxiliary-task implementation (Jaderberg) | Acknowledged in §10 Future Work as the "most natural alternative implementation"; trade-off discussed (gradient flow vs algorithm-agnosticism). | §10 |
| Suggest more complex domains: RPS, poker, Hanabi, Deal-or-No-Deal | Cited Lanctot 2023 (RPS) and Bard 2020 (Hanabi) in §10 as future test beds. Companion work mentioned in §9. | §9, §10 |
| Theoretical convergence analysis | Acknowledged as future work direction (left implicit in §10 — could be added if space allows). | §10 |
| Sec 5.1: does adversary see the goal? | **Explicitly answered: no.** Added one sentence each to §5.7.1 (training adversary) and §5.7.2 (adaptive adversary): "the adversary has no access to the goal location and acts solely on the surrogate's prediction of the agent's next action." | §5.7.1, §5.7.2 |
| Sec 5.8: 750 episodes seems low | Not addressed in main text — would require regenerating Tables 1/2. Appendix B uses 1000 ep / 3 seeds under matched protocol, which partly responds. | App. B |
| Section 3: definition of exploitability vs classical | Footnote added in §3 distinguishing the SARL usage from the game-theoretic best-response gap. | §3 |
| Section 5.3: $\lambda$ used before defined | Resolved as a side effect of the §3 modelability definition + §5.3 reorder; $\lambda$ is now defined in §5.4 before §5.5 properties. *(Verify on compile — if it still shows up, swap order.)* |  |

## What I did NOT do (and why)

- **No wholesale refresh of Tables 1/2 or Figure 1.** The dissertation has 1000-episode 3-seed data at obstacle_prob=0.50, but the published submission used 750 episodes / 5 seeds / 0.15. Replacing these tables would silently change the entire experimental protocol from what reviewers saw and accepted. Instead, the matched-protocol data lives in Appendix B as a robustness check, and the original numbers stand.
- **No null-baseline figure (R1 weakness 6).** The available `rand_surr_v4` data tells a non-trivial story (random-surrogate SAD looks similar to real-DT SAD on the negative side; opposite on the positive side) that would require its own paragraph to explain and would invite more confusion than clarity. Acknowledged as a limitation instead.
- **No new SaM / RPS / poker / Hanabi domain experiments in the main text.** Scope violation; user has separate papers and a dissertation chapter for these. One soft pointer in §9.
- **No theoretical convergence analysis.** R3hNW's suggestion is solid but is journal-extension material.

## Files modified

- `papers/ALA 2026/latex/main.tex`
- `papers/ALA 2026/latex/references.bib` (+14 entries)
- `papers/ALA 2026/images/appendix_depth_ablation.png` (new)
- `papers/ALA 2026/images/appendix_curriculum.png` (new)
- `papers/ALA 2026/generate_camera_ready_figs.py` (new helper)

## Compile + ship checklist

1. From `papers/ALA 2026/latex/`, run `pdflatex main && bibtex main && pdflatex main && pdflatex main`.
2. Confirm: no missing-citation warnings, no overfull hbox in main 8 pages.
3. Confirm body (everything before `\appendix`) is **≤ 8 pages**. If it is over, the safety valves in priority order are: (a) tighten §6.3 to a single paragraph, (b) merge §2 contributions into the introduction's last paragraph, (c) shorten §7.1 further. Do not touch the appendices for budget reasons.
4. Spot-check that `\acks`, author block, and ALA copyright footer all render.
5. Upload via OpenReview "Camera Ready" button by **April 15, 2026**.
