# Final report handoff (Daniel), 2026-12-16

Due **Friday 2026-12-18, 11:59pm**. ACM SIGCONF, main text at most 4 pages, references don't count.

## Where things are

- **Overleaf is the real report.** The team's Overleaf project is the source of truth.
- `report/overleaf_main.tex` is a copy of the Overleaf `main.tex` as of 2026-12-16, with my sections pasted in.
- `report/sections_3_4.tex` has my sections on their own (2.1, 3, 4.1, 4.2), ready to paste.
- `report/figures/budget_curve.png` is Figure 2. It's uploaded to Overleaf under `figures/`.
- `report/main.tex` and `report/references.bib` are the older solo draft (2026-12-15). They are not what the team is using; parts of them (for example, the Methodology and Conclusions text) can be reused.

## Done (mine, all in Overleaf and compiling)

- 2.1 Problem Formulation
- 3 Experimental Setup
- 4.1 Main Results: the budget figure, the budget table, the noise check and the round-robin table
- 4.2 Ablation and Error Analysis: the trained-vs-untrained table and the "why Gumbel falls short" paragraph
- Budget figure: removed the overlapping end-of-line labels (`evaluation/plot_results.py`) and regenerated it.

## Still open

Mine or to chase:
- [ ] The abstract says PUCT-net takes **146 ms** per move, but section 4 says about **0.1 s**. Ask whoever wrote the abstract where 146 ms came from; otherwise change the abstract to "about 0.1 seconds".
- [ ] Ask Amari to check the "Why does Gumbel fall short?" paragraph in 4.2.
- [ ] Ask Landon (game rules) and the training owner (network and loss) to check 2.1.
- [ ] Optional: regenerate the figure without its own title and with bigger fonts (the title prints tiny in the column).

The team's sections:
- [ ] 2.2 Proposed Approach (Kennedy: UCT/PUCT; Amari: Gumbel)
- [ ] 2.3 Implementation Details
- [ ] Figure 1 (pipeline): draw it or drop the box
- [ ] 5 Conclusions

Before submitting:
- [ ] Main text at most 4 pages. It currently ends partway down page 3, and the remaining sections add about 1 page. If it overflows, cut Table 1 (the budget table) first, since the figure shows the same data.
- [ ] Delete the blue `\todo` notes (for example "[Target: 1–2 pages…]").
- [ ] Intro typos: "such at" should be "such as"; "will outperforms" should be "will outperform"; "estimating leaf values" should be "estimates leaf values".
- [ ] Remove the uncited `thakoor2017learning` bibitem and the out-of-date "Background TODO" comment above the bibliography.
- [ ] Confirm the affiliation (the Overleaf says Emory University).

## How the numbers were checked

- **The round robin used the final checkpoint of seed 0 (`checkpoints/seed0/iter_020.pt`).** `results/round_robin_net.csv` doesn't record this, so I replayed the deterministic Policy-vs-RuleBased games with each seed's `iter_020.pt`. Seed 0 reproduced 50 of 50 games; seeds 1 and 2 reproduced 8 and 3.
- **Time per move is estimated, not measured.** I fit each agent's time per move by least squares on the per-game `seconds` and move counts in `results/round_robin_net.csv`. That gives Minimax-d6 about 1.35 s and PUCT-net and Gumbel-net about 0.10 s. The fit is noisy for the fast agents.
- **Round-robin scores were recomputed from the raw CSV** and match Table 2.
- **Regenerating the figure:**
  ```
  .venv/Scripts/python -m evaluation.plot_results \
    --sweep "Network seed 0=results/gumbel_vs_puct_net_seed0.csv" \
    --sweep "Network seed 1=results/gumbel_vs_puct_net_seed1.csv" \
    --sweep "Network seed 2=results/gumbel_vs_puct_net_seed2.csv" \
    --sweep "No network=results/gumbel_vs_uct.csv" --out report/figures
  ```
  Checkpoints are git-ignored, so the replay check and anything else that needs a trained network only runs on a machine that has `checkpoints/`.

## Picking up on another computer

```
git fetch origin
git checkout final-report
```
