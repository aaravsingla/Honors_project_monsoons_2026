# Speaker notes for `research_talk.tex`

About 20 minutes. One line per slide: the point to land. Full spoken scripts for the two main
projects are in `../summer2/docs/PRESENTATION_SCRIPT_ENTRY{1,2}.md`; likely questions are in
`../summer2/docs/INTERVIEW_QA.md`. Every number is from `../summer2/docs/RESULTS.md`.

| # | Slide | Say |
|---|---|---|
| 1 | Title | — |
| 2 | Question and answer | Give the whole answer up front: BC is the strongest learner, the CBF filter makes it safe, and here is how I know. |
| 3 | How the work evolved | Grey boxes are earlier versions I audited and redid; blue is the current, reproducible work. |
| 4 | RL foundations | PPO matters later because it is the optimiser inside GAIL and AIRL. |
| 5 | IL v1 | Show the old numbers only to explain why I threw them out. Lead with flaw 1: nothing beat driving straight at the goal. |
| 6 | Independent study | Prototypes. The CBF never wrapped a learned policy; some figures were not from logs, so I don't use them. |
| 7 | IL v2 design | A comparison only means something if a learner has to avoid obstacles: random endpoints, lidar, and a baseline to beat (33.5 %). |
| 8 | IL v2 results | BC is strong. DAgger +3.5, significant in 1 of 3 seeds. Adversarial IL erodes BC. The gap to the expert dominates. |
| 9 | Adversarial saga | Each attempt had a hypothesis, a probe and an outcome; the recipe was chosen on dev only. |
| 10 | Density / AIRL | Everyone degrades alike. AIRL learned the right reward but could not act on it. |
| 11 | Visual BC vs GAIL | Same conclusion from pixels. Dev selection picks iteration 5, which is the BC start. |
| 12 | Collapse / retraction | The discriminator is at chance, so the reward carries no information. I retracted my earlier +5 pp. |
| 13 | BC action head | I tested my own explanation for weak BC: visual +3.5 (n.s.), lidar no gain. Mostly refuted. |
| 14 | Safety problem | 42 % collisions. Four requirements: any policy, a checkable guarantee, from pixels, real conditions. |
| 15 | CBF filter | Three lines of math, then the design decisions that make it correct in discrete time. |
| 16 | Detector | ε comes from the validation 99th percentile, and its coverage is checked on test. |
| 17 | Static results | 42 → 0.2 % from pixels. The margin is what makes it work. |
| 18 | Moving obstacles | Remaining true-geometry collisions only happen in episodes where the QP was infeasible. ~11 ms per step. |
| 19 | Honest reading | Say the limits before being asked, especially that go-to-goal + filter matches filtered BC. |
| 20 | Trustworthiness | Locked tests, seeds, paired tests, logged figures, kept failures, audited claims. |
| 21 | Next steps | End with the question for the advisor. |
| 22 | Backup | For questions about numbers. |
