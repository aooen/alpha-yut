# Training and deploying alpha-yut

[English overview](../README.md) · [한국어](./ko/training-guide.md) · [Benchmark report](./benchmark-report.md)

The value network estimates the probability that the player about to act will win. The coach reports each move from your perspective. C++ runs the game, generates self-play trajectories and evaluates the search tree. PyTorch trains a scalar value function. The same C++ transition code handles every throw and move in training, evaluation and the standalone coach.

## Reproduce the release

Run the commands from the project root in a fresh checkout. Use Python 3.10 or newer, a C++17 compiler, Make and a POSIX shell. The release used Python 3.13.5, NumPy 2.6.0, pybind11 3.1.0 and PyTorch 2.16.0 on an Apple Silicon CPU. The trainer used six simulation threads and four PyTorch threads. The [native deployment instructions](#export-and-deploy) cover running the coach with just its executable and weights.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[train,test]'
python -m pytest -q
```

**The release spans two rule versions.** The [base checkpoint](../artifacts/base-3072000.pt) contains 3,000 iterations of 1,024 games under the original Back-Do rule. Under that rule, a player with no active piece lost all banked moves on a fresh Back-Do. The current engine keeps the Back-Do if the player also holds a forward move.

Fine-tuning from that checkpoint adds 80 × 1,024 = **81,920 games** under the corrected rule, for **3,153,920 games** through iteration 3,080. A fresh run using the corrected rule throughout will follow a different trajectory.

```sh
python -m yut.train --resume artifacts/base-3072000.pt --extend 80 \
  --out runs/finetune --device cpu --threads 6 --eval-every 20 --reset-best
```

The optimizer and exponential moving average (EMA) carry over. `--reset-best` starts a fresh validation record for the new rules. Validation runs at iterations 3,020, 3,040, 3,060 and 3,080 with 3,000 games per opponent, depth 2 and one bonus throw.

The [release checkpoint](../artifacts/checkpoint.pt) holds the final online and EMA weights. Both inference formats use the final EMA. [Session settings](../benchmarks/sessions.jsonl), [per-iteration losses](../benchmarks/train.jsonl) and [validation results](../benchmarks/validation.jsonl) record the run.

### Optional historical replay

To regenerate the original base from random initialization, use a separate clean copy and apply the [legacy rule patch](./legacy-backdo.patch) only for this stage. Install the build helpers into the active environment for the direct extension rebuilds. Finish all running games before rebuilding the extension.

```sh
python -m pip install setuptools pybind11
patch -p1 < docs/legacy-backdo.patch
python setup.py build_ext --inplace --force
python -m yut.train --out runs/legacy --iterations 3000 --games 1024 \
  --batch 4096 --seed 84627 --lr 0.0024 --start-lambda 0.88 --end-lambda 0.36 \
  --exploration 0.10 --exact-after 0.12 --ema 0.22 --eval-every 150 \
  --eval-games 3000 --eval-seed 17413 --eval-depth 2 --eval-bonus 1 \
  --device cpu --threads 6
patch -R -p1 < docs/legacy-backdo.patch
python setup.py build_ext --inplace --force
python -m pytest -q
```

If training stops while the legacy patch is active, reverse the patch and rebuild before testing, benchmarking or exporting a release. To fine-tune your regenerated base, substitute `runs/legacy/last.pt` for the supplied base in the fine-tuning command and use a fresh output directory. To study the corrected rule from the first game, run the training command on an unpatched build with a new output path.

### Checkpoints and reproducibility

[The trainer](../yut/train.py) writes `last.pt` and `last.npz` every ten iterations and at each evaluation, including the final iteration. Each evaluation also saves `step-<six-digit iteration>.npz`. When the win rate against the risk-aware opponent strictly improves, the trainer updates `best.pt` and `best.npz`.

The `.pt` file stores the online network, EMA target, AdamW state, configuration, best validation score, iteration and cumulative sample and game counts. On resume, the saved configuration determines the batch size, number of games per iteration, seeds and learning schedule. You can override the evaluation interval with `--eval-every`. The smaller `.npz` contains only the EMA weights and inference metadata.

For a short stop-and-restart test, use a new directory. The final command runs a separate comparison of uninterrupted and resumed training and checks the shipped weights against PyTorch.

```sh
python -m yut.train --out runs/restart --iterations 6 --games 64 --batch 1024 \
  --eval-every 3 --eval-depth 1 --eval-bonus 0 --device cpu --threads 2 --stop-after 3
python -m yut.train --resume runs/restart/last.pt --device cpu --threads 2
python -m scripts.verify_training
```

`--stop-after` is an absolute iteration. `--extend` increases the saved plan's length and recalculates the remaining cosine schedule. Use it once when extending a completed run. If a continuation is interrupted, resume its own `last.pt` without extending it again.

Each iteration seeds NumPy with the training seed and absolute iteration number. NumPy draws the simulation seed, then shuffles the samples. C++ assigns each game a stream by index, so worker scheduling preserves sample order. Compiler, device and library differences can change floating-point values and close move choices.

For new experiments, `--device auto` times 32 updates after five warm-up updates on CPU and available CUDA or MPS devices. On macOS, use an ordinary terminal for PyTorch. The trainer checks for a sandbox before importing PyTorch to avoid a native initialization failure.

## Game state and movement

[The rules engine](../native/rules.hpp) stores four sorted route codes per side, the player to move, the winner, six movement counts and a flag indicating that a throw is due. Each legal action combines a physical source square with a held result. Duplicate results produce a single choice at a given source. Starting from reserve moves one piece. A stack moves together and adopts the incoming route when it merges with another friendly stack.

The 29 playable squares are the 20 perimeter squares and nine interior squares. The two off-board states bring the public ID range to 0–30.

| Public IDs | Meaning |
|---|---|
| 0 | Reserve |
| 1–19, 20 | Perimeter 01–19 and exit (출) |
| 21–25 | A1, A2, center (방), B1, B2 |
| 26–29 | C1, C2, D1, D2 |
| 30 | Finished |

The compile-time `paths` table maps a route code and roll index to another route code. Shortcuts activate on **departure** from 05 or 10. Crossing the center from A2 continues to B1, while crossing from C2 continues to D1. Starting a new forward move at the center always leads to D1. Landing on exit leaves the group on the board. Moving past exit finishes it.

### Why the engine tracks `via`

`square(code)` determines collisions. The full route code preserves the predecessor through repeated backward moves. Public IDs 0–30 encode the default arrival paths. [The Python parser](../yut/game.py) exposes the additional history as an `@via` suffix.

| Internal codes | Physical squares | History retained |
|---|---|---|
| 31 | Center | Entered through C2. The default is A2. |
| 32–33 | D1, D2 | Departed the center after entering through A2. The default route came from C2. |
| 34–35 | Exit | Arrived through D2 after C2 or A2, respectively. The default exit predecessor is 19. |
| 36–40 | 15–19 | Reached 15 from B2, so a later Back-Do from 15 returns to B2. |
| 41 | Exit | Reached exit through 19 after the B2 branch. |

For example, `출@D2-A2` goes back through D2, D1, center and A2 in four Back-Do moves. A Back-Do from 01 goes to the default exit and another goes to 19.

### Throws and turn boundaries

Each stick independently shows the flat face with probability 3/5 and the round face with probability 2/5. The engine samples uniformly from 5⁴ = 625 integer buckets. The six result indices in order are Back-Do, Do, Gae, Geol, Yut and Mo, with step values `[-1, 1, 2, 3, 4, 5]` and weights `[24, 72, 216, 216, 81, 16]`. The marked stick alone showing its flat face distinguishes Back-Do. The same integer weights drive the training and search expectations.

Yut and Mo each grant a new throw immediately. Capturing an opposing stack sends the whole stack to reserve and grants one throw. The player retains unspent results. Once all owed throws are resolved, they can spend those results in any legal order.

If the acting player has no active piece and holds only Back-Do results, the turn ends. With Yut plus Back-Do and all four pieces in reserve, the player first enters at 04, then moves back to 03. Mo plus Back-Do similarly gives 05 then 04. A capture in either sequence may add a throw before the next move. The first player to finish all four pieces wins immediately.

## State features and network

[The encoder](../native/network.hpp) constructs a 384-element binary vector. The acting side occupies indices 0–175 and its opponent occupies 176–351. The following offsets are relative to the start of each side's block. A unary field sets its first `n` bits for count `n`, saturating at its width.

| Offsets | Meaning |
|---|---|
| 0–123 | Four unary occupancy bits per public ID, including reserve and finish |
| 124–134 | Flags for route codes 31–41 |
| 135–138 | Number of distinct groups on the board, unary |
| 139–156 | Three six-bit masks of results allowing a capture of at least one, two or three pieces |
| 157–159 | Largest stack size minus one, unary |
| 160–175 | Coarse remaining distance, unary |

The distance estimate adds 21 for every reserve piece and `21 − progress(square) − corner(square)` once per active group. The feature count is `min(16, floor((distance + 2) / 5))`. Finished pieces contribute zero.

Indices 352–375 encode up to four copies of each result. Indices 376–381 encode up to six total moves. Bit 382 indicates a pending throw and bit 383 indicates seat 1 to act. The rules engine retains the full counts.

The network has 40,097 trainable parameters. Linear layers map 384 → 96 → 32 → 1 with ReLU after each hidden layer. Training uses binary cross-entropy with logits and AdamW with weight decay 0.0001. Inference applies a sigmoid to obtain a win probability. For single-state evaluation, C++ sums the rows of the transposed first weight matrix that correspond to active input bits.

## Self-play and TD learning

[The simulator](../native/simulation.hpp) uses a frozen EMA snapshot for both seats over each iteration. Both players evaluate the immediate successor of each legal action. They usually choose the best action and sometimes sample uniformly for exploration. The trajectory includes turn starts, pending throws and decisions with unspent moves. A completed game supplies its actual winner.

Let `V(s)` estimate the acting player's chance of winning. For the backward pass through a trajectory, write `U(s)` for the same prediction in seat 0's frame. It equals `V(s)` on seat 0's turn and `1 − V(s)` on seat 1's turn. Set the terminal return to 1 for a seat 0 win and 0 for a loss. Compute each earlier return with the following recurrence.

```text
G[t] = clamp(B[t] + λ[t] × (G[t+1] − U(s[t+1])), 0, 1)
```

- For a decision, `B[t]` is the greedy successor's value in seat 0's frame. Seat 0 maximizes and seat 1 minimizes. An exploratory choice that differs from the greedy action cuts the trace by setting `λ[t]` to zero.
- For a sampled throw, `B[t]` equals the actual successor's prediction. This gives the usual blend of that prediction and the subsequent return.
- With exact throw backups, `B[t]` is the weighted average of the six successor predictions. One actual throw still determines the trajectory. The residual in the equation propagates the difference between that path's return and its prediction.

The target for each training example is `G[t]` for seat 0 or `1 − G[t]` for seat 1. The optimizer processes one shuffled pass over the samples, then updates the target parameters as `target += ema × (online − target)`. In the release configuration, `ema = 0.22`. The learning rate, exploration rate and λ follow cosine schedules. The base training switched to exact throw backups at iteration 361, after 12% of its schedule. All 80 fine-tuning iterations use these backups.

## Expectimax at inference time

[Search](../native/search.hpp) maximizes the acting player's value at decisions and takes a probability-weighted mean at throws. A change of turn consumes one unit of depth and maps the child's value to `1 − V`. Another move or throw for the same player preserves both perspective and depth.

| Setting | Computation at a decision | Trade-off |
|---|---|---|
| 0-ply · `--depth 0` | Play each candidate once and evaluate its successor | Cheapest. The network estimates all subsequent choices and throws. |
| `--depth 1` | Resolve the current player's turn within the search limits | Evaluates competing orders of banked moves and capture continuations. |
| `--depth 2` | Also consider the opponent's reply turn | More work per decision. Explicitly accounts for likely replies and immediate retaliation. |

The first throw of a new turn is free. A pending throw at the search root also counts as free, including one requested with `--throw-due`. `--bonus` permits 0–3 additional throws along a path, shared across both turns. The coach defaults to depth 2 with two bonus throws. Search returns an exact win or loss for a terminal state. It uses the network when the depth reaches zero, another extra throw would exceed the budget or a descendant has more than four held moves. The coach still ranks every legal first action. Search caches repeated positions together with their remaining budgets. For improvements, compare both win rate and evaluation time on matching seeds before increasing search depth.

## Export and deploy

Export the EMA tensors from the fine-tuning run to separate Python and C++ inference files. To use the shipped checkpoint directly, replace `runs/finetune/last.pt` with `artifacts/checkpoint.pt`. The exporter creates the output directories.

```sh
python -m yut.export --checkpoint runs/finetune/last.pt \
  --npz runs/finetune/model.npz --bin runs/finetune/alpha-yut.bin
make coach
./build/alpha-yut coach --model runs/finetune/alpha-yut.bin \
  --me '01x2,05,CENTER@C2' --opp 'EXIT@D2,08x2' --rolls 'yut,gae'
```

If the project and NumPy are installed, you can also regenerate the binary from the [packaged NPZ](../yut/model.npz) without loading PyTorch. The byte comparison below checks that the two distributions contain the same model.

```sh
mkdir -p runs/check
python -m yut.export --from-npz yut/model.npz --bin runs/check/alpha-yut.bin
cmp runs/check/alpha-yut.bin artifacts/alpha-yut.bin
```

The [exporter](../yut/export.py) writes a 32-byte little-endian header with format `<8sIIIIQ`. It contains the eight ASCII bytes `ALPHAYUT`, version 1, dimensions 384, 96, 32 and a 64-bit game count. The payload holds six row-major, little-endian float32 arrays in order, with shapes `w1[96,384]`, `b1[96]`, `w2[32,96]`, `b2[32]`, `w3[1,32]`, `b3[1]`. Total file size is 160,420 bytes. The [native loader](../native/coach_model.hpp) checks the header, length and finite values, then transposes the two hidden-layer matrices for inference.

Build with `make coach` on the target platform. Deploy `build/alpha-yut` and [the native model](../artifacts/alpha-yut.bin) together. The default model path is relative to the working directory. Use `--model` for a different location. Native inference requires neither Python nor PyTorch.

## Evaluation protocol

The training seed is 84627. Intermediate validation uses 17413. The release uses separate seeds for paired matches (6209173) and calibration (991024). Keep the final test seeds out of model selection. Use a new seed for a fresh holdout if you tune against the published results.

```sh
mkdir -p runs/check
python -m yut.benchmark --model yut/model.npz --games 20000 --seed 6209173 \
  --depth 2 --bonus 2 --threads 6 --opponents risk greedy random \
  --output runs/check/final.json --raw-dir runs/check/raw
python -m scripts.compare --games 20000 --seed 6209173 --threads 2 \
  --output runs/check/comparison.json --raw-dir runs/check/raw
python -m yut.calibration --model yut/model.npz --games 100000 --seed 991024 --threads 3 \
  --depth 2 --bonus 2 --sim-depth 1 --sim-bonus 1 \
  --output runs/check/calibration.json --raw runs/check/raw/calibration.npy
```

These commands evaluate the packaged weights. To benchmark a local experiment, pass its NPZ path to `--model` in the benchmark and calibration commands. The comparison script uses the packaged model.

[Paired matches](../yut/benchmark.py) give the AI 10,000 games per seat against each opponent. Within a pair, the agents swap seats while the throw stream for each seat stays fixed. Each agent can consume a different prefix of its seat's stream. Separate random streams handle random moves and heuristic tie breaks. The [baselines](../native/bots.hpp) sample uniformly over legal actions, score progress and captures, or subtract the risk of losing each group on the opponent’s next throw.

Averaging the two binary outcomes yields a pair score of 0, 0.5 or 1. The 95% normal interval uses the mean of the 10,000 pair scores plus or minus 1.96 times their sample standard deviation divided by the square root of the pair count. The endpoints are bounded to [0, 1].

[Calibration](../yut/calibration.py) measures how well predicted chances track actual wins. Before each game the simulator samples an integer from 1 through 40 uniformly. After that many completed turns, it records the network and search predictions immediately before the next throw, from the next player's perspective. Games that end before this observation have no eligible sample. Each game contributes at most one prediction pair. The actual game uses the faster depth-1 policy with one bonus throw for both seats.

The Brier score averages squared prediction errors. Expected calibration error (ECE) groups predictions into ten equal-width probability bins and averages the absolute gap between mean prediction and observed win rate, weighted by bin size. These metrics describe the sampled turn-start positions under the evaluation policy. Individual move estimates can have larger errors.

## Extending the implementation

- **Rules.** Change [the shared transition table and game logic](../native/rules.hpp), then update [route invariants](../tests/test_invariants.py) and [rule tests](../tests/test_rules.py). Rebuild both the Python extension and native coach. Rerun baselines with the same new rule set.
- **Features or layers.** Keep the C++ input layout, [PyTorch model](../yut/train.py), [Python bindings](../native/bindings.hpp), exporter and native loader in sync. Version any incompatible feature layout, including one that keeps the old dimensions. Existing weights depend on each bit's meaning.
- **Search.** Compare [expectimax](../native/search.hpp) with the reference recursion in [the AI tests](../tests/test_ai.py). Confirm [standalone and Python action values](../tests/test_standalone.py) agree on every legal first move, including captures, bonus throws and backward moves through junctions.
