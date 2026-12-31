# alpha-yut benchmark report

[English overview](../README.md) · [한국어](./ko/benchmark-report.md) · [Training guide](./training-guide.md) · [Data and column definitions](../benchmarks/README.md)

**The released coach won 13,577 of 20,000 games against the risk-aware bot.** Its seat-balanced win rate was **67.885%** with a paired 95% confidence interval of **67.31%–68.46%**. The lower bound clears the 60% target. These results describe this ruleset and these opponents. Human play and other regional rules are outside the evaluation.

## Final matches

Each of the three opponents played 20,000 games against the same frozen model. These 60,000 games used the coach defaults, `--depth 2 --bonus 2`. All matches used the corrected Back-Do rule. When a player has no active piece, a banked forward move lets the player enter the board and still use Back-Do.

<!-- table main -->

| Opponent | Wins / 20,000 | First | Second | Mean | Paired 95% CI |
|---|---:|---:|---:|---:|---:|
| Risk-aware | 13,577 | 68.50% | 67.27% | **67.885%** | 67.31%–68.46% |
| Advance and capture | 14,184 | 71.20% | 70.64% | **70.920%** | 70.36%–71.48% |
| Random | 19,000 | 94.83% | 95.17% | **95.000%** | 94.70%–95.30% |

<!-- end table -->

![Win rates by opponent with paired 95% intervals](./charts/win-rates.svg)

### Opponents and controls

The [three baselines](../native/bots.hpp) use the same [rules engine](../native/rules.hpp) as the AI. Random samples uniformly from distinct legal actions. Advance and capture (`greedy`) scores progress, shortcuts, stacking, finishing and captures. Risk-aware (`risk`) also subtracts the expected cost of losing exposed groups on the next single throw. It counts each threatening throw at most once per target, even when multiple enemy groups could make the capture.

To measure baseline strength, we ran two more matchups of 20,000 games each. The player named first in each row is the one whose wins are counted.

<!-- table baselines -->

| Matchup | Wins / 20,000 | First | Second | Mean | Paired 95% CI |
|---|---:|---:|---:|---:|---:|
| Risk-aware vs. advance and capture | 10,480 | 53.06% | 51.74% | **52.400%** | 51.83%–52.97% |
| Risk-aware vs. random | 17,818 | 89.19% | 88.99% | **89.090%** | 88.67%–89.51% |

<!-- end table -->

### What a pair controls

The [simulator](../native/simulation.hpp) starts both games with four pieces per side in reserve. Each pair has one stream of throws for the starting seat and one for the second seat. The agents swap seats in the second game. The streams repeat from the beginning, so a given seat sees the same first throw, the same second throw and so on. Captures and game length can change how many throws a seat consumes. Separate random streams handle action selection and tie breaking. The simulator raises an error if its safety limits are exceeded. It never scores a timeout as a draw or silently drops a game.

Each seat contributes 10,000 outcomes per matchup. For pair `i`, let `p[i]` be the average of the two win indicators. The 10,000 values are 0, 0.5 or 1. The [paired interval](../yut/benchmark.py) is the mean of these values ± 1.959964 times their sample standard deviation divided by √10,000, clipped to [0, 1]. The intervals quantify sampling variation for a fixed model and opponent. They do not include variation across separately trained models.

## What search adds

The settings are written as `(depth, bonus)`. Depth counts turns. The bonus limit is shared across a search path. At depth zero the policy scores each immediate successor with the network, using an exact outcome for a terminal move. Depth one searches the remainder of the current turn. Depth two includes the opponent's reply. [Search limits](./training-guide.md#expectimax-at-inference-time) bound long chains of extra throws.

<!-- table depth -->

| Settings vs. risk-aware | Wins / 20,000 | First | Second | Mean | Paired 95% CI |
|---|---:|---:|---:|---:|---:|
| (0, 0) | 13,311 | 66.95% | 66.16% | **66.555%** | 65.98%–67.13% |
| (1, 1) | 13,482 | 67.81% | 67.01% | **67.410%** | 66.83%–67.99% |
| (2, 1) | 13,586 | 68.46% | 67.40% | **67.930%** | 67.35%–68.51% |
| (2, 2) | 13,577 | 68.50% | 67.27% | **67.885%** | 67.31%–68.46% |

<!-- end table -->

We reused the same 10,000 pairs for all four policies. To estimate differences, [the table generator](../scripts/report_tables.py) subtracts the two policy scores **within each pair**, then calculates a normal interval across these differences. Each interval is for one comparison, with no multiple-comparison adjustment.

<!-- table deltas -->

| Contrast | Change in percentage points | Paired 95% CI in points |
|---|---:|---:|
| Current turn (1, 1) minus value only (0, 0) | +0.855 | [+0.477, +1.233] |
| Reply (2, 1) minus current turn (1, 1) | +0.520 | [-0.035, +1.075] |
| Two extra throws (2, 2) minus one (2, 1) | -0.045 | [-0.271, +0.181] |
| Coach default (2, 2) minus value only (0, 0) | +1.330 | [+0.738, +1.922] |

<!-- end table -->

The default coach gained 1.330 percentage points over value-only play. The observed gain from adding the opponent's turn at a fixed one-throw budget was smaller, and its interval includes zero. The difference between one and two bonus throws at depth two was just nine wins in 20,000 games. A smaller search budget is reasonable when response time matters.

## Training history and model selection

| Stage | Iterations | Self-play games added | Training states added | Validation schedule |
|---|---:|---:|---:|---|
| Original rule | 1–3,000 | 3,072,000 | 255,819,662 | First iteration, then every 150 |
| Corrected Back-Do | 3,001–3,080 | 81,920 | 6,745,067 | Every 20 |
| Total | 3,080 | 3,153,920 | 262,564,729 | 25 checkpoints |

State counts include repeated observations. Each validation used 3,000 games per opponent with search (2, 1). The first 21 checkpoints used the original rule, which discarded a banked move after a fresh Back-Do with no active piece. The final four used the correction. The two panels use different horizontal scales. The vertical scale is shared.

![Validation against each opponent before and after the rules change](./charts/learning.svg)

The highest risk-aware validation result during fine-tuning was 2,042/3,000 at iteration 3,060. The release uses the **last** EMA checkpoint at iteration 3,080, which scored 2,033/3,000 on that validation stream. We evaluated the frozen release on separate seeds. The training curve spans a rule change and cannot isolate the effect of fine-tuning alone.

| Purpose | Seed or range |
|---|---:|
| Self-play training, with per-iteration seeds | 84627 |
| Repeated validation | 17413 |
| Final matches and search comparisons | 6209173 |
| Random-turn calibration | 991024 |
| Example positions, fast rollouts | 130205–130210 |
| Example positions, full rollouts | 480718–480723 |

[Session settings](../benchmarks/sessions.jsonl) · [Training log](../benchmarks/train.jsonl) · [Validation CSV](../benchmarks/learning.csv) · [Final results](../benchmarks/final.json) · [Comparison results](../benchmarks/comparison.json)

## How accurate are the win probabilities?

Before each of 100,000 independent self-play games, [the calibration experiment](../yut/calibration.py) picked a uniform integer from 1 to 40. After that many completed turns, it recorded a prediction for the player about to throw. **69,628 games** reached a nonterminal observation. Each contributed one position. The other games ended before observation and contributed none. Both players used the faster (1, 1) policy for actual play.

<!-- table calibration -->

| Predictor | Brier score | Expected calibration error in percentage points |
|---|---:|---:|
| Network | 0.20688 | 0.330 |
| Expectimax (2, 2) | 0.20671 | 0.388 |

<!-- end table -->

The Brier score averages squared prediction errors. Expected calibration error (ECE) averages the absolute difference between predicted and observed win rates across ten equal-width probability bins, weighted by sample count. Lower is better for both. Search had slightly lower squared error and slightly higher ECE. For example, in its 60–70% bin, the mean prediction was 64.52% and the observed win rate was 63.35% over 8,546 positions. See the [bin counts and Wilson intervals](../benchmarks/calibration.json).

The sampling procedure favors games long enough to reach the selected turn. The results describe pre-throw states under this self-play policy. A small aggregate ECE does not bound the error of a particular move.

## Three starting positions

The opponent has all four pieces in reserve. **Every percentage here is your chance of winning**, including rows where the opponent throws next. The coach estimates the position before that throw. Fast rollouts play 50,000 games per row with (1, 1) on both sides. Full rollouts play 2,500 per row with the coach's (2, 2) policy.

<!-- table positions -->

| Your pieces | Next throw | Coach | Fast win rate | Full win rate | Full adjusted (95% CI) |
|---|---|---:|---:|---:|---:|
| [06]×4 | You | 88.25% | 87.36% | 87.28% | 87.43% (87.06%–87.81%) |
| [06]×4 | Opponent | 79.63% | 78.92% | 79.16% | 78.62% (78.19%–79.06%) |
| [02] [10]×3 | You | 81.07% | 80.71% | 80.12% | 79.97% (79.51%–80.43%) |
| [02] [10]×3 | Opponent | 74.12% | 73.36% | 72.44% | 72.83% (72.31%–73.35%) |
| [05] [07]×3 | You | 79.27% | 77.86% | 78.12% | 77.89% (77.42%–78.37%) |
| [05] [07]×3 | Opponent | 69.44% | 68.48% | 68.40% | 68.00% (67.47%–68.53%) |

<!-- end table -->

All three positions illustrate the value of moving next. For the four-piece stack on 06, the coach estimates 88.25% on your turn and 79.63% on the opponent's turn. The rollout results also show that the model can be optimistic on these particular boards.

The adjusted estimate uses a control variate. At each throw, [the simulator](../native/simulation.hpp) adds the probability-weighted mean of all six successor values minus the value of the sampled successor, always from your perspective. This difference has conditional mean zero. The adjustment leaves the sampled moves and winners unchanged. The reported interval uses the standard error of the adjusted samples. Both [fast](../benchmarks/positions.json) and [full](../benchmarks/positions_full.json) results also include Wilson intervals for the raw win rates.

## Reproduce and audit

Start with the [installation instructions](./training-guide.md#reproduce-the-release), then run the [match, comparison and calibration commands](./training-guide.md#evaluation-protocol). Recreate the position files from the project root in the same environment.

```sh
mkdir -p runs/check
python -m yut.positions --rollouts 50000 --threads 2 --json > runs/check/positions.json
python -m yut.positions --sim-depth 2 --sim-bonus 2 --control \
  --rollouts 2500 --threads 2 --seed 480718 --json > runs/check/positions_full.json
```

The checks below read the packaged evidence in [benchmarks/](../benchmarks/). They recompute match totals and uncertainty from the saved arrays, check the training schedule and calibration, and verify the exported model, tables and charts. The replay option repeats the first 100 games of each of the eight matchups. It can be increased to 20,000 for a complete replay on the same platform. Different compilers can change close floating-point decisions.

```sh
python -m scripts.verify_results --replay 100
python -m scripts.report_tables --check
python -m scripts.render_charts --check
```

To regenerate the tables and charts after replacing the benchmark data, run the last two commands without `--check` and review the narrative separately. The [training checks](./training-guide.md#checkpoints-and-reproducibility) also verify the PyTorch checkpoint and optimizer continuity.
