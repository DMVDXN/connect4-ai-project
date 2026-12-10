**Network: Gumbel-net vs. PUCT-net, averaged over 3 training seeds**

| Budget | Seed 0 | Seed 1 | Seed 2 | Mean | 95% interval |
|---|---:|---:|---:|---:|---:|
| 2 | 47% | 44% | 26% | 39% | [31%, 47%] |
| 4 | 34% | 16% | 36% | 29% | [22%, 35%] |
| 8 | 37% | 35% | 35% | 36% | [28%, 43%] |
| 16 | 42% | 46% | 52% | 47% | [38%, 55%] |
| 32 | 37% | 44% | 39% | 40% | [33%, 47%] |
| 64 | 44% | 49% | 49% | 47% | [41%, 54%] |
| 128 | 53% | 52% | 47% | 51% | [44%, 58%] |
| 256 | 59% | 46% | 51% | 52% | [45%, 59%] |

*Scores are from Gumbel-net's side; 150 games per budget in total. The interval pools all seeds, treating the two side-swapped games from each opening under each seed as one paired observation.*
