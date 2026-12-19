# Row-Structure DEV Diagnostics (R67 / R68) — Optional, Not Gold

Candidate 80x128x128 native crop protocol vs adapted baseline on surface point labels; rows from label
row indices (R67 30 crops / R68 30 crops). DEV diagnostics only; R68 provenance gate failed; no
official/read-text claim.

| dataset | checkpoint | row-centered AUROC | row-centered AUPRC | within-row pairwise AUROC | row-mean AUROC | row-profile share | rows |
|---|---|---:|---:|---:|---:|---:|---:|
| R67 PHerc0500P2 | baseline | 0.5229 | 0.4905 | 0.5568 | 0.5119 | 0.3765 | 988 |
| R67 | ckpt250 | **0.5764** | **0.5378** | **0.5931** | 0.4993 | 0.4953 | 988 |
| R68 PHerc0841 w00 | baseline | 0.4567 | 0.1365 | 0.3025 | 0.7954 | 0.7103 | 1188 |
| R68 | ckpt250 | **0.5218** | **0.1607** | **0.5243** | **0.8699** | 0.7456 | 1188 |

Interpretation: candidate improves within-row ordering on both dev scrolls, but R67 row-mean profile
slightly drops; row-profile share increases (more row-level signal). Not sufficient for readable-text
claims; full pooled/macro metrics in `evidence/*_eval.json`.
