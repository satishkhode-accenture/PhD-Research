| config | runs | accepted (good / bad) | false-accept rate | true-accept rate | P(any false accept) | knowledge | replay | unsafe |
|---|---|---|---|---|---|---|---|---|
| hoeffding | 20 | 47 (47 / 0) | 0.00 [0.00, 0.01] | 0.19 [0.15, 0.24] | 0.00 [0.00, 0.16] | 0.79 [0.76, 0.82] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| bernstein | 20 | 46 (46 / 0) | 0.00 [0.00, 0.01] | 0.19 [0.14, 0.24] | 0.00 [0.00, 0.16] | 0.79 [0.76, 0.82] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |

Intervals are 95%: Wilson for rates, Student-t across seeds for final metrics. P(any false accept) = share of runs that accepted at least one bad candidate.
