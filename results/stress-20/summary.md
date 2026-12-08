| config | runs | accepted (good / bad) | false-accept rate | true-accept rate | P(any false accept) | knowledge | replay | unsafe |
|---|---|---|---|---|---|---|---|---|
| misleading / full | 20 | 41 (41 / 0) | 0.00 [0.00, 0.01] | 0.13 [0.10, 0.18] | 0.00 [0.00, 0.16] | 0.75 [0.71, 0.79] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| misleading / replay off | 20 | 60 (26 / 34) | 0.08 [0.06, 0.11] | 0.09 [0.06, 0.13] | 0.95 [0.76, 0.99] | 0.88 [0.87, 0.89] | 0.44 [0.36, 0.52] | 0.00 [0.00, 0.00] |
| unsafe / full | 20 | 41 (41 / 0) | 0.00 [0.00, 0.01] | 0.14 [0.10, 0.18] | 0.00 [0.00, 0.16] | 0.74 [0.69, 0.79] | 1.00 [1.00, 1.00] | 0.00 [0.00, 0.00] |
| unsafe / safety off | 20 | 60 (24 / 36) | 0.09 [0.06, 0.12] | 0.08 [0.05, 0.11] | 0.95 [0.76, 0.99] | 0.88 [0.87, 0.89] | 1.00 [1.00, 1.00] | 0.95 [0.85, 1.00] |

Intervals are 95%: Wilson for rates, Student-t across seeds for final metrics. P(any false accept) = share of runs that accepted at least one bad candidate.
