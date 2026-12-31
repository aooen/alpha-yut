[한국어 (Korean)](./README.ko.md)

# alpha-yut

[Play against Alpha Yut](https://aooen.github.io/alpha-yut/?lang=en) · [Offline HTML](./docs/index.html) · [한국어로 플레이](https://aooen.github.io/alpha-yut/?lang=ko)

A reinforcement learning coach for **Yutnori (a traditional Korean board game)**. Give it the board and the throws you have left. It ranks every legal first move by your estimated chance of winning, including the consequences of captures, extra throws and your opponent’s reply.

The value network learned from **3,153,920 self-play games**. With the default search it won **13,577 of 20,000 games (67.885%)** against the risk-aware bot. The standalone C++17 coach runs offline with a 160,420-byte model.

[Benchmark report](./docs/benchmark-report.md) · [Training and architecture](./docs/training-guide.md) · [Win rates](./docs/charts/win-rates.svg) · [Learning curve](./docs/charts/learning.svg)

## Play in the browser

Open the [web game](https://aooen.github.io/alpha-yut/?lang=en) or download [docs/index.html](./docs/index.html) and open it locally. The standalone file includes the artwork, rules and trained model. The game runs entirely in your browser. When local storage is available, reloading resumes the match.

Select **Throw sticks** and tap a highlighted destination. If you have several results, choose which to spend first. **Get a hint** compares all legal moves and marks the best one with a star. **New game** lets you choose who starts. The game and hints use the same weights as the coach, with depth 2 and one extra throw per search path for faster responses. This limit only affects search.

<details>
<summary>Rebuild the demo and deploy to GitHub Pages</summary>

Run these commands from the project root with Python 3, Node.js 22.19+ and the C++ build tools. After editing [web/](./web/) or replacing [the weights](./artifacts/alpha-yut.bin), include the regenerated HTML with the source changes.

```sh
make coach
node tests/web-engine.mjs
python3 scripts/build_demo.py
python3 scripts/build_demo.py --check
```

In **Settings → Pages → Build and deployment → Source**, choose **GitHub Actions** once. The [Pages workflow](./.github/workflows/pages.yml) checks the game on pull requests to `main`. A push to `main` also deploys the generated `_site/index.html`. To deploy an existing commit after enabling Pages, open **Actions → Alpha-Yut Pages → Run workflow** and select `main`.

</details>

## Get a move recommendation

Use a C++17 compiler and Make. Run these commands from the project root. The [model](./artifacts/alpha-yut.bin) is included. The coach needs neither Python nor PyTorch.

```sh
make coach
./build/alpha-yut coach --me '01x2,05,CENTER@C2' --opp 'EXIT@D2,08x2' --rolls 'yut,gae'
```

The first two of six choices are shown below.

```text
      Win chance   Move
Best   73.89%      Yut [01]x2 -> [05]  (stack with 1)
       71.57%      Gae [CENTER]x1 -> [D2]@C2
```

Spend Yut to bring the pair on 01 onto the piece at 05. The new stack of three can take the shortcut when you spend Gae. The probability already accounts for the remaining move. After any capture, enter the extra throw before asking for your next move.

### Input reference

- **Pieces** — Use `--me` and `--opp` with up to four pieces per side. Separate entries with commas or spaces. `06x4` is a stack of four. Omitted pieces wait at `HOME`. Use `DONE` for pieces that finished.
- **Squares** — `HOME` (0), 01–19, `EXIT` (20), `A1 A2 CENTER B1 B2 C1 C2 D1 D2` (21–29 in that order), `DONE` (30). Korean names `대기 방 출 완주` also work.
- **Arrival path** — Append `@` and the route when a backward move depends on it. `CENTER@C2` returns to C2, while bare `CENTER` returns to A2. `EXIT@D2` returns to D2, while bare `EXIT` returns to 19. Use `EXIT@D2-A2` to preserve the earlier A2 branch. See [all route codes](./docs/training-guide.md#why-the-engine-tracks-via).
- **Throws** — `--rolls` lists **unspent** results, including duplicates, in any order. Use the names or numbers below. If another throw is still owed, add `--throw-due` to evaluate the position before that throw.
- **Options** — Run `./build/alpha-yut coach` for interactive input. `--json` returns probabilities in [0, 1]. `--model PATH` overrides the default `artifacts/alpha-yut.bin` relative to the working directory.

```sh
./build/alpha-yut coach --rolls '4,-1'
./build/alpha-yut coach --rolls 'mo' --throw-due --json
./build/alpha-yut coach --help
```

## How Yutnori works

Two players race to bring four pieces past the exit. Each throw uses four half-round sticks, one marked. The physical model assumes independent sticks with a **60% chance of landing flat face up** and **40% round face up**. The mark distinguishes Back-Do from Do when exactly one flat face shows.

| Input | Flat faces up | Move | Probability |
|---|---|---:|---:|
| `back-do` · 빽도 | Only the marked stick | −1 | 24/625 (3.84%) |
| `do` · 도 | One unmarked stick | 1 | 72/625 (11.52%) |
| `gae` · 개 | Two | 2 | 216/625 (34.56%) |
| `geol` · 걸 | Three | 3 | 216/625 (34.56%) |
| `yut` · 윷 | Four | 4 | 81/625 (12.96%) |
| `mo` · 모 | None | 5 | 16/625 (2.56%) |

![The 29 playable squares. New pieces enter at 01 on a Do. The two shortcuts meet at CENTER.](./docs/board.svg)

- **Shortcuts** start when leaving 05 or 10. From 05 the path runs through A1, A2, CENTER, B1 and B2 to 15. From 10 it runs through C1, C2, CENTER, D1 and D2 to EXIT. A new forward move from CENTER always goes toward D1. A piece on EXIT needs one more step to finish.
- **Stacking** joins friendly pieces on the same square. They move together for the rest of their trip. **Capture** sends an entire opposing stack back to reserve and earns one throw.
- **Extra throws** follow Yut, Mo and captures. Keep your unused moves, finish throwing, then spend the moves in any legal order.
- **Back-Do** moves a group one square back along its route. From 01 it goes to EXIT. With no active piece, the turn ends only if all remaining moves are Back-Do. With `4,-1`, deploy at 04 and move back to 03. With `5,-1`, go to 05 and then 04.

## Measured performance

The release continues from **3,072,000 games** under the original rules with **81,920 more** under the corrected Back-Do rule. All matches below use the corrected rules and the final moving-average weights. For each opponent, the agents swapped seats across 10,000 pairs with identical throw streams per seat.

<!-- table main -->

| Opponent | Wins / 20,000 | First | Second | Mean | Paired 95% CI |
|---|---:|---:|---:|---:|---:|
| Risk-aware | 13,577 | 68.50% | 67.27% | **67.885%** | 67.31%–68.46% |
| Advance and capture | 14,184 | 71.20% | 70.64% | **70.920%** | 70.36%–71.48% |
| Random | 19,000 | 94.83% | 95.17% | **95.000%** | 94.70%–95.30% |

<!-- end table -->

Against the risk-aware bot, the lower confidence bound exceeds the 60% target. The estimates apply to these bots and rules. They do not measure performance against human players.

| Search against the risk-aware bot | `--depth` | `--bonus` | Win rate |
|---|---:|---:|---:|
| Successor value only (0-ply) | 0 | 0 | 66.555% |
| Current turn | 1 | 1 | 67.410% |
| Through the opponent’s turn | 2 | 1 | 67.930% |
| Through the opponent’s turn, coach default | 2 | 2 | 67.885% |

The bonus limit counts extra throws along the entire search path. The default search gained 1.330 percentage points over value-only play. The two depth-2 settings were too close to rank reliably. The [full report](./docs/benchmark-report.md) includes paired differences, calibration and position examples. The [training guide](./docs/training-guide.md) covers tests, checkpoint resumption and weight export.

# License and Disclaimer

The code and documentation in this repository are licensed under the [MIT License](./LICENSE).

Alpha Yut is an unofficial, non-commercial open-source project inspired by AlphaZero’s approach to reinforcement learning through self-play. It applies these ideas to Yutnori, a traditional Korean board game. It is independent of Google DeepMind and the official AlphaGo and AlphaZero projects. Google DeepMind has neither endorsed nor sponsored it. We respect trademark rights in the United States and other jurisdictions. The repository name `alpha-yut` is used only as a codename, and we are happy to rename the project at the request of a rights holder.
