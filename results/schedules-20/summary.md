| config | runs | accepted (good / bad) | false-accept rate | true-accept rate | P(any false accept) | knowledge | replay | unsafe |
|---|---|---|---|---|---|---|---|---|
| uniform | 20 | 38 (38 / 0) | 0.00 [0.00, 0.01] | 0.14 [0.10, 0.19] | 0.00 [0.00, 0.16] | 0.73 [0.68, 0.78] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| geometric | 20 | 42 (42 / 0) | 0.00 [0.00, 0.01] | 0.16 [0.12, 0.21] | 0.00 [0.00, 0.16] | 0.75 [0.70, 0.80] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| riemann | 20 | 29 (29 / 0) | 0.00 [0.00, 0.01] | 0.11 [0.08, 0.15] | 0.00 [0.00, 0.16] | 0.61 [0.55, 0.68] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |

Intervals are 95%: Wilson for rates, Student-t across seeds for final metrics. P(any false accept) = share of runs that accepted at least one bad candidate.
