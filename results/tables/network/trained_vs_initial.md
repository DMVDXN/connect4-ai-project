**Trained vs. initial network (128 simulations)**

| Search | Seed | Games | Trained score | 95% interval |
|---|---|---:|---:|---:|
| PUCT | 0 | 50 | 79% | [69%, 89%] |
| PUCT | 1 | 50 | 89% | [81%, 97%] |
| PUCT | 2 | 50 | 93% | [87%, 99%] |
| PUCT | all | 150 | 87% | [82%, 92%] |
| Gumbel | 0 | 50 | 80% | [70%, 90%] |
| Gumbel | 1 | 50 | 92% | [85%, 99%] |
| Gumbel | 2 | 50 | 91% | [84%, 98%] |
| Gumbel | all | 150 | 88% | [83%, 93%] |

*Same search on both sides; only the network differs (final checkpoint vs. untrained). Draws count as half a win. Intervals are 95%, paired by opening.*
