"""Cost scaling of the three procedures of Section 5.7 (Experiment 1, nu ~ 1.69814).

For each degree p and level N (n = N + p - 1 free DOFs) it times, after compilation:
  online   one query of the proposed method: network forward pass and mesh construction
           (predict_s), then assembly and Galerkin solve (solve_s)
  alg1     one iteration of Algorithm 1 on 1/2 eta^2: normalized value and gradient, Adam
           update and projection, with the host synchronization of the production loop
  train    the per-sample cost of a training step: value and gradient, with respect to the
           network weights, of one term of the eq. 26 loss (network forward pass, Galerkin
           solve, estimator, adjoint and backpropagation through the network). The optimizer
           update over the 1.2e3 weights is shared by the batch and negligible. A batched step
           is not timed: on CPU, vmap over the dense solver costs about five times more per
           sample for N >= 128
Each quantity is the median over --repeats blocks; a block repeats the operation until it
lasts at least --min-block seconds. Levels above 256 reuse the T and h_min of N = 256.

Usage:
    python 1D/scripts/cost_scaling_1d.py --levels 2 4 8 16 32 64 128 256 512 1024 2048 4096 \
        --out data_results_v2/icelake/cost_scaling/cost_scaling_1d.csv
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO), str(REPO / "1D")]

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd

from common._precision import DEFAULT_DTYPE
from src.config import H_MIN_SCHEDULE, T_SCHEDULE
from src.nonparametric.alg1_ladder import compiled_objective
from src.nonparametric.discretization import solve_state, stiffness_quadrature_order
from src.parametric.continuation import load_checkpoint
from src.parametric.positional_density_network import cell_xi, forward_scalar, gauge_fix, saturate
from src.parametric.training import _make_per_beta_loss, make_uniform_eta2_fn

BETA = 1.6981387835801958


def extend_schedules(levels):
    for p in (2, 3):
        for N in levels:
            T_SCHEDULE[p].setdefault(int(N), T_SCHEDULE[p][256])
            H_MIN_SCHEDULE[p].setdefault(int(N), H_MIN_SCHEDULE[p][256])


def timed(fn, repeats, min_block):
    fn()
    out = []
    for _ in range(int(repeats)):
        k, t0 = 0, time.perf_counter()
        while True:
            fn()
            k += 1
            dt = time.perf_counter() - t0
            if dt >= min_block:
                break
        out.append(dt / k)
    return float(np.median(out))


def online_fns(params, p, N):
    T, h = float(T_SCHEDULE[p][N]), float(H_MIN_SCHEDULE[p][N])
    q, xi = stiffness_quadrature_order(p), cell_xi(N)

    @jax.jit
    def predict(beta):
        return saturate(gauge_fix(forward_scalar(params, beta, xi, N)), T)

    solve = jax.jit(lambda theta, beta: solve_state(theta, p, q, h, beta)[0])
    return predict, solve


def alg1_iteration(p, N, beta):
    _, vg = compiled_objective("eta", p, N)
    f, _ = compiled_objective("eta", p, N)
    T = float(T_SCHEDULE[p][N])
    scale = abs(float(f(jnp.zeros((N,), dtype=DEFAULT_DTYPE), float(beta))))
    opt = optax.adam(optax.exponential_decay(1e-2, 1000, 1e-2, end_value=1e-4), eps=1e-20)
    state = {"theta": 0.01 * jnp.sin(jnp.arange(N, dtype=DEFAULT_DTYPE)), "best": np.inf}
    state["opt"] = opt.init(state["theta"])

    def step():
        v, g = vg(state["theta"], float(beta), scale)
        v = float(v)
        if np.isfinite(v) and v < state["best"]:
            state["best"] = v
        upd, state["opt"] = opt.update(g, state["opt"], state["theta"])
        state["theta"] = jnp.clip(optax.apply_updates(state["theta"], upd), -T, T)
        state["theta"].block_until_ready()

    return step


def train_sample(params, p, N, beta):
    h = float(H_MIN_SCHEDULE[p][N])
    per_beta = _make_per_beta_loss(p, N, h)
    vg = jax.jit(jax.value_and_grad(per_beta))
    denom = make_uniform_eta2_fn(p, N, h)(jnp.asarray([beta], dtype=DEFAULT_DTYPE))[0]
    b = jnp.asarray(beta, dtype=DEFAULT_DTYPE)

    def step():
        loss, g = vg(params, b, denom)
        float(loss)
        jax.block_until_ready(g)

    return step


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
    ap.add_argument("--degrees", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--parts", nargs="+", default=["online", "alg1", "train"])
    ap.add_argument("--train-max-N", type=int, default=4096)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--min-block", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data_results_v2/icelake/cost_scaling/cost_scaling_1d.csv")
    a = ap.parse_args()
    extend_schedules(a.levels)
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in a.degrees:
        ckpt = REPO / "data_results" / "singular" / f"p{p}" / "checkpoints" / f"p{p}_seed{a.seed}" / "checkpoint_final.npz"
        params = load_checkpoint(ckpt)
        for N in a.levels:
            row = dict(p=p, N=N, n=N + p - 1)
            if "online" in a.parts:
                predict, solve = online_fns(params, p, N)
                theta = predict(BETA)
                row["predict_s"] = timed(lambda: predict(BETA).block_until_ready(), a.repeats, a.min_block)
                row["solve_s"] = timed(lambda: solve(theta, BETA).block_until_ready(), a.repeats, a.min_block)
                row["online_s"] = row["predict_s"] + row["solve_s"]
            if "alg1" in a.parts:
                row["alg1_iter_s"] = timed(alg1_iteration(p, N, BETA), a.repeats, a.min_block)
            if "train" in a.parts and N <= a.train_max_N:
                row["train_per_sample_s"] = timed(train_sample(params, p, N, BETA), a.repeats, a.min_block)
            rows.append(row)
            print(json.dumps(row), flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
    meta = dict(cpu=platform.processor() or platform.machine(), platform=platform.platform(),
                jax=jax.__version__, optax=optax.__version__, beta=BETA, seed=a.seed,
                levels=a.levels, repeats=a.repeats, min_block=a.min_block,
                env={k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS",
                                                    "XLA_FLAGS", "JAX_PLATFORMS")})
    try:
        meta["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
