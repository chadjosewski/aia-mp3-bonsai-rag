# Spot check 2: a second, local judge

Chad ran Qwen3.6-35B-A3B (local) over the same 20 blind pairs of spot check 2 (2026-12-16), reported as a
table of verdicts; prompt and serving setup as Chad gives them (open item below). The comparison is
computed from `spotcheck_chad_verdicts.json`, `spotcheck_key.json` (GPT-5.4 mini, `judge_v2`) and
`spotcheck_qwen36_35b_a3b_verdicts.json`.

| Pair | yes/not agreement | kappa | rows that differ on yes | same three-way verdict |
| --- | ---: | ---: | --- | ---: |
| Qwen vs Chad | 0.90 | 0.80 | 1, 7 | 15/20 |
| GPT judge_v2 vs Chad | 0.90 | 0.80 | 1, 7 | 16/20 |
| Qwen vs GPT judge_v2 | 1.00 | 1.00 | none | 19/20 |

Both judges differ from Chad on the same two rows (1: an identifier whose table row is cut off; 7:
a passage on material sets for a question about property sets) and agree with each other on every
yes/not-yes call. Open item: the prompt and serving setup of the Qwen run, for the record.
