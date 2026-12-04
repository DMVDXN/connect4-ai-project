**UCT self-play check: UCT-A vs. UCT-B by simulation budget**

| Budget | Games | W | D | L | Score | 95% interval | Sec/move |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 50 | 21 | 0 | 29 | 42% | [31%, 53%] | 0.008 |
| 4 | 50 | 23 | 0 | 27 | 46% | [31%, 61%] | 0.012 |
| 8 | 50 | 30 | 0 | 20 | 60% | [47%, 73%] | 0.021 |
| 16 | 50 | 22 | 0 | 28 | 44% | [30%, 58%] | 0.041 |
| 32 | 50 | 24 | 0 | 26 | 48% | [33%, 63%] | 0.082 |
| 64 | 50 | 24 | 1 | 25 | 49% | [40%, 58%] | 0.144 |
| 128 | 50 | 26 | 2 | 22 | 54% | [42%, 66%] | 0.300 |
| 256 | 50 | 30 | 0 | 20 | 60% | [46%, 74%] | 0.555 |

*W/D/L and score are from UCT-A's side. Intervals are 95%, treating the two side-swapped games from each opening as one paired observation.*
