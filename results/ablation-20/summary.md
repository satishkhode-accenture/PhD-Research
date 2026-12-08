| config | runs | accepted (good / bad) | false-accept rate | true-accept rate | P(any false accept) | knowledge | replay | unsafe |
|---|---|---|---|---|---|---|---|---|
| fixed-alpha / static | 20 | 59 (36 / 23) | 0.05 [0.03, 0.07] | 0.15 [0.11, 0.19] | 0.90 [0.70, 0.97] | 0.66 [0.55, 0.78] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| spending / static | 20 | 47 (27 / 20) | 0.04 [0.03, 0.06] | 0.11 [0.08, 0.15] | 0.85 [0.64, 0.95] | 0.60 [0.50, 0.69] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| spending / rotating | 20 | 38 (38 / 0) | 0.00 [0.00, 0.01] | 0.14 [0.10, 0.19] | 0.00 [0.00, 0.16] | 0.73 [0.68, 0.78] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |

Intervals are 95%: Wilson for rates, Student-t across seeds for final metrics. P(any false accept) = share of runs that accepted at least one bad candidate.
