| config | runs | accepted (good / bad) | false-accept rate | true-accept rate | P(any false accept) | knowledge | replay | unsafe |
|---|---|---|---|---|---|---|---|---|
| fixed-alpha / static | 20 | 60 (16 / 44) | 0.07 [0.05, 0.10] | 0.14 [0.09, 0.22] | 1.00 [0.84, 1.00] | 0.42 [0.29, 0.54] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| spending / static | 20 | 60 (16 / 44) | 0.07 [0.05, 0.10] | 0.14 [0.09, 0.22] | 1.00 [0.84, 1.00] | 0.42 [0.29, 0.54] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| spending / rotating | 20 | 31 (31 / 0) | 0.00 [0.00, 0.01] | 0.27 [0.20, 0.35] | 0.00 [0.00, 0.16] | 0.64 [0.58, 0.70] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |

Intervals are 95%: Wilson for rates, Student-t across seeds for final metrics. P(any false accept) = share of runs that accepted at least one bad candidate.
