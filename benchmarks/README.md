# alpha-yut evaluation data

[Benchmark report](../docs/benchmark-report.md) · [Training procedure](../docs/training-guide.md) · [English overview](../README.md) · [한국어](../README.ko.md)

| File | Contents |
|---|---|
| [sessions.jsonl](./sessions.jsonl) | Base and fine-tuning configuration, iteration ranges and hardware selection |
| [train.jsonl](./train.jsonl) | One record per self-play iteration, including cumulative sample counts and training schedules |
| [validation.jsonl](./validation.jsonl) · [learning.csv](./learning.csv) | The same validation checkpoints in nested and tabular form. The rule change follows iteration 3,000. |
| [final.json](./final.json) | The released model against all three baselines |
| [comparison.json](./comparison.json) | Baseline strength and search depth comparisons |
| [calibration.json](./calibration.json) | Random-turn predictions, outcomes by probability bin and calibration metrics |
| [positions.json](./positions.json) · [positions_full.json](./positions_full.json) | Fixed positions with two different rollout policies |
| [raw/](./raw/) | Match results and calibration observations as NumPy arrays |

Each matchup in the two match reports has a corresponding `raw/<result key>.npy` file. Each row records the named agent's win indicator, turns, moves, number of pieces captured by both sides combined, then counts of Back-Do, Do, Gae, Geol, Yut and Mo. Consecutive rows form a pair, with the named agent playing first and then second.

[raw/calibration.npy](./raw/calibration.npy) has four columns. They hold the number of completed turns selected in advance, network probability, search probability and the observed win indicator for the next player. If the game ended before sampling, the last three entries are −1. The [verification script](../scripts/verify_results.py) reads the arrays with pickling disabled.
