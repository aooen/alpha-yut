"""Self-play TD(lambda). Only this module's training entry point imports Torch."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from . import _core
from .ai import DEFAULT_THREADS, FORMAT, save
from .benchmark import benchmark


def check_training_runtime():
    # In this macOS seatbelt profile, loading libtorch can terminate the process
    # before Python gets the chance to raise an exception. Fail before dlopen.
    if sys.platform == "darwin":
        import ctypes

        try:
            sandboxed = (
                ctypes.CDLL("/usr/lib/libsandbox.1.dylib").sandbox_check(os.getpid(), None, 0) != 0
            )
        except (OSError, AttributeError):
            sandboxed = os.environ.get("CODEX_SANDBOX") == "seatbelt"
        if sandboxed:
            raise SystemExit(
                "macOS 제한 환경에서 PyTorch 초기화를 건너뛰었습니다. "
                "학습은 일반 터미널에서 실행해 주세요. 코치와 평가는 바로 사용할 수 있습니다."
            )


@dataclass
class Config:
    iterations: int = 400
    games: int = 1024
    batch: int = 4096
    seed: int = 271828
    lr: float = 0.003
    start_lambda: float = 0.90
    end_lambda: float = 0.62
    exploration: float = 0.14
    exact_after: float = 0.30
    ema: float = 0.55
    eval_every: int = 50
    eval_games: int = 1000
    eval_seed: int = 17413
    eval_depth: int = 1
    eval_bonus: int = 1

    def validate(self):
        if self.iterations < 1 or not 1 <= self.games <= 32768 or self.batch < 1:
            raise ValueError("iterations, games, batch must be positive (games <= 32768)")
        if self.eval_games < 1000 or self.eval_games % 2 or self.eval_every < 1:
            raise ValueError("eval-games must be even and >= 1000, eval-every >= 1")
        if (
            not math.isfinite(self.lr)
            or self.lr <= 0
            or self.ema <= 0
            or not (0 <= self.seed < 2**64 and 0 <= self.eval_seed < 2**64)
        ):
            raise ValueError("invalid learning rate, seed, or EMA")
        for x in (self.exploration, self.start_lambda, self.end_lambda, self.ema, self.exact_after):
            if not 0 <= x <= 1:
                raise ValueError("training fractions must be in [0,1]")
        if self.eval_depth not in range(3) or self.eval_bonus not in range(4):
            raise ValueError("eval-depth 0..2, eval-bonus 0..3")

    def schedule(self, step):
        t = (step - 1) / max(self.iterations - 1, 1)
        cosine = 0.5 + 0.5 * math.cos(math.pi * t)
        lr = self.lr * (0.10 + 0.90 * cosine)
        eps = self.exploration * (0.10 + 0.90 * cosine)
        lam = self.end_lambda + (self.start_lambda - self.end_lambda) * cosine
        return lr, eps, lam, t >= self.exact_after


def make_model(torch):
    nn = torch.nn
    d, h, k = _core.dims
    return nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, k), nn.ReLU(), nn.Linear(k, 1))


def update(torch, model, opt, x, y):
    opt.zero_grad(set_to_none=True)
    logits = model(x.float()).squeeze(-1)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    opt.step()
    return loss.detach()


def select_device(torch, requested, batch):
    available = ["cpu"]
    if torch.cuda.is_available():
        available.append("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        available.append("mps")
    if requested != "auto":
        if requested not in available:
            raise ValueError(f"{requested} unavailable, available devices {available}")
        return requested, {}
    timings = {}
    for name in available:
        try:
            model = make_model(torch).to(name)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            size = min(batch, 16384)
            x = torch.randint(2, (size, _core.dims[0]), dtype=torch.uint8).to(name)
            y = torch.rand(size).to(name)
            for _ in range(5):
                loss = update(torch, model, opt, x, y)
            loss.item()  # synchronize before and after timing
            start = time.perf_counter()
            for _ in range(32):
                loss = update(torch, model, opt, x, y)
            loss.item()
            timings[name] = round((time.perf_counter() - start) * 1000 / 32, 5)
        except (RuntimeError, NotImplementedError) as exc:
            if name == "cpu":
                raise
            print(f"{name}에서 이 모델을 실행할 수 없습니다. {exc}", flush=True)
    return min(timings, key=timings.get), timings


def weights(model):
    return [p.detach().cpu().numpy().copy() for p in model.parameters()]


def append_json(path, obj):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def checkpoint(torch, path, **state):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(dict(format=FORMAT, **state), tmp)
    tmp.replace(path)


def train(
    cfg,
    out,
    resume,
    requested,
    threads,
    stop_after=None,
    extend=0,
    eval_interval=None,
    reset_best=False,
):
    check_training_runtime()
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        raise SystemExit(
            "학습에는 PyTorch가 필요합니다. uv pip install -e '.[train]'으로 설치해 주세요."
        ) from None

    torch.set_num_threads(min(threads, 4))
    if extend < 0 or (extend and not resume):
        raise ValueError("--extend는 --resume과 함께 양수로 지정해 주세요.")
    saved = None
    if resume:
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        if saved["format"] != FORMAT:
            raise ValueError("incompatible training checkpoint")
        cfg = Config(**saved["config"])
        if extend:
            cfg = replace(cfg, iterations=cfg.iterations + extend)
    if eval_interval is not None:
        cfg = replace(cfg, eval_every=eval_interval)
    cfg.validate()
    out.mkdir(parents=True, exist_ok=True)
    if not resume and any(
        (out / filename).exists()
        for filename in ("last.pt", "best.pt", "train.jsonl", "validation.jsonl")
    ):
        raise ValueError("기존 학습 기록이 있습니다. --resume 또는 다른 --out을 지정해 주세요.")
    device, timing = select_device(torch, requested, cfg.batch)
    print(
        f"torch={torch.__version__} device={device} batch_ms={timing} threads={threads}", flush=True
    )
    torch.manual_seed(cfg.seed)
    model = make_model(torch).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.0001)
    start, best, games, positions = 0, -1.0, 0, 0
    target = weights(model)
    if saved:
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        target = [t.numpy().copy() for t in saved["target"]]
        start, best = saved["step"], saved["best"]
        games, positions = saved["games"], saved["positions"]
    if reset_best:
        best = -1.0
    last = min(cfg.iterations if stop_after is None else stop_after, cfg.iterations)
    if last <= start:
        raise ValueError(f"이미 {start}회차까지 완료된 체크포인트입니다.")
    append_json(
        out / "sessions.jsonl",
        {
            "config": asdict(cfg),
            "torch": str(torch.__version__),
            "device": device,
            "batch_ms": timing,
            "threads": threads,
            "start": start,
            "end": last,
            "reset_best": reset_best,
        },
    )
    for step in range(start + 1, last + 1):
        tic = time.perf_counter()
        lr, eps, lam, exact = cfg.schedule(step)
        for group in opt.param_groups:
            group["lr"] = lr
        # Each iteration has a deterministic RNG for both games and shuffling.
        rng = np.random.default_rng([cfg.seed, step])
        seed = int(rng.integers(0, 2**63))
        x, y = _core.selfplay(_core.Net(target), cfg.games, seed, threads, eps, lam, exact)
        sim_time = time.perf_counter() - tic
        order = rng.permutation(len(y))
        inputs = torch.from_numpy(x[order]).to(device)
        labels = torch.from_numpy(y[order]).to(device)
        losses = []
        for k in range(0, len(y), cfg.batch):
            sl = slice(k, k + cfg.batch)
            losses.append(update(torch, model, opt, inputs[sl], labels[sl]) * len(y[sl]))
        loss = torch.stack(losses).sum().item() / len(y)
        if not math.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step}")
        for old, new in zip(target, weights(model)):
            old += cfg.ema * (new - old)
        games += cfg.games
        positions += len(y)
        elapsed = time.perf_counter() - tic
        append_json(
            out / "train.jsonl",
            {
                "step": step,
                "games": games,
                "positions": positions,
                "loss": loss,
                "lr": lr,
                "epsilon": eps,
                "td_lambda": lam,
                "exact": exact,
                "selfplay_s": sim_time,
                "total_s": elapsed,
            },
        )
        if step == start + 1 or step % 10 == 0 or step == last:
            print(
                f"step {step}/{cfg.iterations}  games={games:,}  positions={positions:,}  "
                f"BCE={loss:.5f}  sim={sim_time:.3f}s total={elapsed:.3f}s",
                flush=True,
            )
        evaluate = step == 1 or step % cfg.eval_every == 0 or step == last
        improved = False
        if evaluate:
            result = benchmark(
                _core.Net(target),
                cfg.eval_games,
                cfg.eval_seed,
                cfg.eval_depth,
                cfg.eval_bonus,
                threads,
            )
            append_json(
                out / "validation.jsonl",
                {
                    "step": step,
                    "games": games,
                    "seed": cfg.eval_seed,
                    "depth": cfg.eval_depth,
                    "bonus": cfg.eval_bonus,
                    "results": result,
                },
            )
            improved = result["risk"]["rate"] > best
            best = max(result["risk"]["rate"], best)
            save(out / f"step-{step:06d}.npz", target, games)
        if evaluate or step % 10 == 0:
            state = {
                "step": step,
                "config": asdict(cfg),
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "target": [torch.from_numpy(p) for p in target],
                "games": games,
                "positions": positions,
                "best": best,
            }
            checkpoint(torch, out / "last.pt", **state)
            save(out / "last.npz", target, games)
            if improved:
                checkpoint(torch, out / "best.pt", **state)
                save(out / "best.npz", target, games)
    return best


def main(argv=None):
    p = argparse.ArgumentParser(prog="yut train", description="TD(λ) 자가 대국 학습 및 중간 평가")
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", type=Path, help="체크포인트의 학습 설정을 그대로 복원합니다.")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    p.add_argument("--threads", default=DEFAULT_THREADS, type=int)
    p.add_argument("--extend", type=int, default=0, help="재개 시 전체 학습 일정을 N회 연장합니다.")
    p.add_argument("--stop-after", type=int, help="지정 회차에서 저장하고 일시 정지합니다.")
    p.add_argument("--reset-best", action="store_true", help="이전 검증 최고 기록을 초기화합니다.")
    for name, value in asdict(Config()).items():
        if name == "eval_every":
            p.add_argument(
                "--eval-every", type=int, dest="eval_interval", help="재개 시에도 적용할 평가 주기"
            )
            continue
        p.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = vars(p.parse_args(argv))
    cfg = Config(**{k: args.pop(k) for k in asdict(Config()) if k != "eval_every"})
    if not 1 <= args["threads"] <= 128:
        p.error("threads must be 1..128")
    out = args.pop("out") or (args["resume"].parent if args["resume"] else Path("runs/main"))
    try:
        train(cfg, out, requested=args.pop("device"), **args)
    except (ValueError, FileNotFoundError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
