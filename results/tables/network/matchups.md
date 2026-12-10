**Head-to-head scores (row agent vs. column agent)**

| Agent | Minimax-d6 | PUCT-net-128 | Gumbel-net-128 | UCT-128 | Gumbel-128 | RuleBased | Policy | Random |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Minimax-d6 | - | 69% | 85% | 92% | 83% | 96% | 86% | 100% |
| PUCT-net-128 | 31% | - | 55% | 59% | 77% | 86% | 90% | 100% |
| Gumbel-net-128 | 15% | 45% | - | 49% | 63% | 76% | 90% | 100% |
| UCT-128 | 8% | 41% | 51% | - | 62% | 74% | 72% | 98% |
| Gumbel-128 | 17% | 23% | 37% | 38% | - | 73% | 64% | 100% |
| RuleBased | 4% | 14% | 24% | 26% | 27% | - | 56% | 96% |
| Policy | 14% | 10% | 10% | 28% | 36% | 44% | - | 94% |
| Random | 0% | 0% | 0% | 2% | 0% | 4% | 6% | - |

*Each cell is the row agent's score; draws count as half a win.*
