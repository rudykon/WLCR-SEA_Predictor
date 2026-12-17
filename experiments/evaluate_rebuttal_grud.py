from __future__ import annotations

"""Post hoc WAPE-reselection control for GRU-D-Direct-Aug and planning-cost check.

Replicates the exact WAPE-selection protocol from
``experiments/evaluate_rebuttal_controls.py`` for GRU-D-Direct-Aug (15% mixed
augmentation, seeds 42..46, inner macro WAPE on August 10-11 breaking ties by
fit-frozen THS then earlier epoch, refit on August 3-11), scores the 5-member
ensemble across all 8 holdout conditions (clean, 20% block, 20% timeline-tail,
30% asynchronous, 50% block, 50% timeline-tail, 50% asynchronous, 50% MCAR)
against frozen WLCR-SEA (A6_mixed_aug) with 5,000 paired cell-cluster bootstrap
replicates (727 cells, seed 42), and evaluates the offline PRB planning-cost
proxy C_gamma (gamma in {1, 3, 9}) for WLCR-SEA versus WAPE-reselected
DLinear-Aug, PatchTST-Aug, GRU-D-Direct-Aug, and Static-Aug after verifying the
C_gamma implementation against archived Table 10 results.

From the project root:
  PYTHONPATH=. python3 -B experiments/evaluate_rebuttal_grud.py \\
      --output artifacts/reproduction/rebuttal_20261216_grud --devices 0,1

No original scripts or pre-existing artifacts
under artifacts/reproduction/ are modified.
"""

import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from experiments import analyze_downstream_prb as prb
from experiments import cache_downstream_predictions as cache
from experiments import estimate_paired_robustness as stats
from experiments import train_neural_baselines as nn
from experiments import train_wlcr_sea as runner
from experiments import wlcr_sea_model as sea

SEEDS = runner.DEFAULT_SEEDS
A6 = "A6_mixed_aug"
MODEL_NAME = "grud_direct"
BATCH_SIZE = 128
MAX_EPOCHS = 100
PATIENCE = 10
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 42
EXPECTED_CLUSTERS = 727
EXPECTED_BOOTSTRAP_COUNTS_SHA256 = (
    "e136e2166b7ec9412eafc2f9f070b41420cfa5c8b6167721ad7572479c3c6a23"
)
PLANNING_SCENARIOS = (
    "clean",
    "block_0.50",
    "timeline_tail_0.50",
    "asynchronous_0.50",
)
PLANNING_RATIOS = prb.RATIOS  # (1.0, 3.0, 9.0)
STATIC = replace(
    sea.VARIANTS["A0_horizon_indicator"],
    name="static_step_indicator_aug",
    augmentation="mixed",
)
DOWNSTREAM_PRB_DIR = cache.ROOT / "artifacts/reproduction/analysis/downstream_prb_20261019"
REBUTTAL_CONTROLS_DIR = cache.ROOT / "artifacts/reproduction/rebuttal_20261216"


def assert_arrays_equal(left: np.ndarray, right: np.ndarray, label: str = "arrays") -> None:
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape:
        raise AssertionError(f"{label} shape mismatch: {a.shape} != {b.shape}")
    same = (
        np.array_equal(a, b, equal_nan=True)
        if a.dtype.kind in "fc" or b.dtype.kind in "fc"
        else np.array_equal(a, b)
    )
    if not same:
        raise AssertionError(f"{label} values differ")


def wape(actual: np.ndarray, prediction: np.ndarray) -> float:
    if prediction.shape != actual.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid forecast")
    y = actual.astype(np.float64)
    p = prediction.astype(np.float64)
    return float(
        np.mean(np.nansum(np.abs(y - p), axis=(0, 1)) / np.nansum(np.abs(y), axis=(0, 1)))
    )


def check_view(meta: dict[str, object], name: str, seed: int, stage: str) -> None:
    expected = cache.read_json(
        cache.ROOT / cache.MODELS[A6][0] / "job_reports" / f"{A6}_seed{seed}.json"
    )[stage + "_corruption"]
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError(f"{name} seed {seed}: different {stage} corruption")


# ---------------------------------------------------------------------------
# Mathematically equivalent, numerically verified GRU-D forward acceleration
# ---------------------------------------------------------------------------

@torch.jit.script
def _grud_recurrent_loop(
    gi: torch.Tensor,
    gamma_h: torch.Tensor,
    w_hh: torch.Tensor,
    b_hh: torch.Tensor,
    hidden: torch.Tensor,
) -> torch.Tensor:
    """Exact GRU-D recurrent update using precomputed input projections.

    Matches ``nn.GRUDDirect`` calling ``nn.GRUCell(cell_in_t, gamma_h_t * h)``
    step-by-step across all 336 hours.
    """
    steps = gi.shape[0]
    w_hh_t = w_hh.t()
    for step in range(steps):
        h_dec = gamma_h[step] * hidden
        gh = torch.addmm(b_hh, h_dec, w_hh_t)
        i_r, i_z, i_n = gi[step].chunk(3, dim=1)
        h_r, h_z, h_n = gh.chunk(3, dim=1)
        r = torch.sigmoid(i_r + h_r)
        z = torch.sigmoid(i_z + h_z)
        n = torch.tanh(i_n + r * h_n)
        hidden = (1.0 - z) * n + z * h_dec
    return hidden


def precompute_elapsed_previous(
    inputs: torch.Tensor,
    train_mean: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-indicator elapsed hours and last observed values exactly.

    Depends strictly on the supplied post-corruption ``(values, masks)`` tensor
    (and fixed zero training-mean prior), never on any learnable parameters or
    future targets.
    """
    if inputs.ndim != 3 or inputs.shape[1:] != (nn.INPUT_HOURS, nn.MODEL_INPUT_CHANNELS):
        raise ValueError(f"unexpected GRU-D inputs shape: {tuple(inputs.shape)}")
    values = inputs[:, :, : nn.TARGET_COUNT]
    masks = inputs[:, :, nn.TARGET_COUNT :]
    batch, steps, channels = masks.shape
    observed = masks > 0.5
    idx = torch.arange(1, steps + 1, device=inputs.device, dtype=torch.int64)[None, :, None]
    last_inc, _ = torch.cummax(torch.where(observed, idx, 0), dim=1)
    elapsed = (idx - last_inc).to(inputs.dtype)
    prev_idx = torch.cat(
        (
            torch.zeros((batch, 1, channels), device=inputs.device, dtype=torch.int64),
            last_inc[:, :-1, :],
        ),
        dim=1,
    )
    if train_mean is None:
        mean_slice = torch.zeros((batch, 1, channels), device=inputs.device, dtype=inputs.dtype)
    else:
        mean_slice = (
            train_mean.to(device=inputs.device, dtype=inputs.dtype)
            .view(1, 1, channels)
            .expand(batch, 1, channels)
        )
    padded = torch.cat((mean_slice, values), dim=1)
    previous = torch.gather(padded, 1, prev_idx)
    return elapsed, previous


def fast_grud_forward(
    model: nn.GRUDDirect,
    inputs: torch.Tensor,
    elapsed: torch.Tensor,
    previous: torch.Tensor,
) -> torch.Tensor:
    """Exact vectorized + scripted forward pass over an unmodified GRUDDirect."""
    values = inputs[:, :, : nn.TARGET_COUNT]
    masks = inputs[:, :, nn.TARGET_COUNT :]
    batch = inputs.shape[0]
    mean = model.train_mean.to(dtype=inputs.dtype, device=inputs.device)
    gamma_x = torch.exp(-torch.relu(model.input_decay(elapsed)))
    decayed_previous = gamma_x * previous + (1.0 - gamma_x) * mean
    imputed = masks * values + (1.0 - masks) * decayed_previous
    gamma_h = torch.exp(-torch.relu(model.hidden_decay(elapsed))).transpose(0, 1).contiguous()
    cell_in = torch.cat((imputed, masks), dim=2)
    gi = F.linear(cell_in, model.gru_cell.weight_ih, model.gru_cell.bias_ih).transpose(0, 1).contiguous()
    hidden = inputs.new_zeros((batch, model.hidden_size))
    hidden = _grud_recurrent_loop(
        gi, gamma_h, model.gru_cell.weight_hh, model.gru_cell.bias_hh, hidden
    )
    return model.head(hidden).reshape(batch, nn.FORECAST_HOURS, nn.TARGET_COUNT)


def disable_jit_profiling() -> None:
    torch._C._jit_set_profiling_executor(False)
    torch._C._jit_set_profiling_mode(False)


def verify_fast_grud_equivalence(device: torch.device) -> dict[str, float]:
    """Assert exact forward and gradient agreement against unmodified GRUDDirect."""
    disable_jit_profiling()
    nn.set_deterministic_seed(12345)
    sample_x = torch.randn(32, nn.INPUT_HOURS, nn.MODEL_INPUT_CHANNELS, device=device)
    sample_x[:, :, nn.TARGET_COUNT :] = (
        torch.rand(32, nn.INPUT_HOURS, nn.TARGET_COUNT, device=device) > 0.25
    ).float()
    # Include an all-missing indicator column edge case.
    sample_x[0, :, nn.TARGET_COUNT] = 0.0
    sample_y = torch.randn(32, nn.FORECAST_HOURS, nn.TARGET_COUNT, device=device)
    sample_m = torch.ones(32, nn.FORECAST_HOURS, nn.TARGET_COUNT, device=device)

    max_out_diff = 0.0
    max_grad_diff = 0.0
    max_step_param_diff = 0.0
    for cfg in nn.MODEL_CONFIGS[MODEL_NAME]:
        nn.set_deterministic_seed(42)
        m = nn.build_model(MODEL_NAME, cfg).to(device)
        assert torch.all(m.train_mean == 0.0)
        m.eval()
        m.zero_grad()
        ref_out = m(sample_x)
        nn.masked_l1(ref_out, sample_y, sample_m).backward()
        ref_grads = {k: v.grad.detach().clone() for k, v in m.named_parameters()}

        el, prev = precompute_elapsed_previous(sample_x, m.train_mean)
        m.zero_grad()
        fast_out = fast_grud_forward(m, sample_x, el, prev)
        nn.masked_l1(fast_out, sample_y, sample_m).backward()
        fast_grads = {k: v.grad.detach().clone() for k, v in m.named_parameters()}

        out_diff = float((fast_out - ref_out).abs().max().item())
        grad_diff = max(
            float((fast_grads[k] - ref_grads[k]).abs().max().item()) for k in ref_grads
        )
        max_out_diff = max(max_out_diff, out_diff)
        max_grad_diff = max(max_grad_diff, grad_diff)

        # Also verify 2 training steps with dropout enabled and identical seed.
        states = {}
        for mode in ("vanilla", "fast"):
            nn.set_deterministic_seed(99)
            tm = nn.build_model(MODEL_NAME, cfg).to(device)
            opt = torch.optim.AdamW(
                tm.parameters(),
                lr=float(cfg["learning_rate"]),
                weight_decay=float(cfg["weight_decay"]),
            )
            tm.train()
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                out = tm(sample_x) if mode == "vanilla" else fast_grud_forward(tm, sample_x, el, prev)
                loss = nn.masked_l1(out, sample_y, sample_m)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tm.parameters(), max_norm=5.0)
                opt.step()
            states[mode] = {k: v.detach().clone() for k, v in tm.state_dict().items()}
        step_diff = max(
            float((states["fast"][k] - states["vanilla"][k]).abs().max().item())
            for k in states["vanilla"]
        )
        max_step_param_diff = max(max_step_param_diff, step_diff)

    if max_out_diff > 1e-5 or max_grad_diff > 1e-5 or max_step_param_diff > 1e-5:
        raise RuntimeError(
            f"fast_grud_forward mismatch: out={max_out_diff}, grad={max_grad_diff}, step={max_step_param_diff}"
        )
    return {
        "max_eval_output_abs_diff": max_out_diff,
        "max_eval_grad_abs_diff": max_grad_diff,
        "max_two_step_train_param_abs_diff": max_step_param_diff,
        "tolerance": 1e-5,
        "passed": True,
    }


def fast_train_one_epoch(
    model: nn.GRUDDirect,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_weight = 0.0
    for inputs, elapsed, previous, targets, masks in loader:
        inputs = inputs.to(device, non_blocking=True)
        elapsed = elapsed.to(device, non_blocking=True)
        previous = previous.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        prediction = fast_grud_forward(model, inputs, elapsed, previous)
        loss = nn.masked_l1(prediction, targets, masks)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        weight = float(masks.sum().item())
        total_loss += float(loss.item()) * weight
        total_weight += weight
    return total_loss / max(total_weight, 1.0)


def fast_predict_normalized(
    model: nn.GRUDDirect,
    inputs: torch.Tensor,
    elapsed: torch.Tensor,
    previous: torch.Tensor,
    *,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    outputs: list[np.ndarray] = []
    loader = DataLoader(
        TensorDataset(inputs, elapsed, previous),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    with torch.no_grad():
        for bx, bel, bprev in loader:
            prediction = fast_grud_forward(
                model,
                bx.to(device, non_blocking=True),
                bel.to(device, non_blocking=True),
                bprev.to(device, non_blocking=True),
            )
            outputs.append(prediction.detach().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def fast_predict_grud_ensemble(
    models: list[nn.GRUDDirect],
    inputs: torch.Tensor,
    normalization: nn.Normalization,
    device: torch.device,
    batch_size: int = BATCH_SIZE,
) -> np.ndarray:
    elapsed, previous = precompute_elapsed_previous(inputs)
    predictions: list[np.ndarray] = []
    for model in models:
        normalized = fast_predict_normalized(
            model, inputs, elapsed, previous, batch_size=batch_size, device=device
        )
        predictions.append(nn.inverse_target(normalized, normalization))
    return np.mean(np.stack(predictions, axis=0), axis=0, dtype=np.float64).astype(np.float32)


# ---------------------------------------------------------------------------
# Phase 1: Candidate selection and final refit workers
# ---------------------------------------------------------------------------

def run_candidate_worker(
    gpu: int,
    seed: int,
    cand_idx: int,
    dataset_dir: Path,
    cand_dir: Path,
) -> dict[str, object]:
    """Run one (seed, candidate) selection loop matching evaluate_rebuttal_controls.fit_neural."""
    torch.set_num_threads(1)
    disable_jit_profiling()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)

    cand_path = cand_dir / f"{MODEL_NAME}_seed{seed}_cand{cand_idx}.json"
    cfg = nn.MODEL_CONFIGS[MODEL_NAME][cand_idx]
    if cand_path.exists():
        cached = cache.read_json(cand_path)
        if (
            cached.get("seed") == seed
            and cached.get("candidate_index") == cand_idx
            and cached.get("config") == cfg
        ):
            print(
                f"[resume] seed={seed} cand={cand_idx} ({cfg['name']}) "
                f"best_epoch={cached['best_epoch']} wape={cached['best_inner_macro_indicator_wape']:.6f}",
                flush=True,
            )
            return cached

    ds = nn.load_dataset_cache(dataset_dir)
    fit = ds.indices_for_dates(nn.FIT_DATES)
    inner = ds.indices_for_dates(nn.INNER_DATES)
    norm = nn.compute_normalization(ds, fit)
    extra, meta = nn.training_augmentation(
        ds, fit, augmentation="mixed", requested_rate=0.15, seed=seed
    )
    check_view(meta, MODEL_NAME, seed, "fit")
    fit_x, fit_y, fit_m = nn.prepared_tensors(ds, fit, norm, additional_missing=extra)
    fit_el, fit_prev = precompute_elapsed_previous(fit_x)

    inner_x = nn.prepared_inputs(ds, inner, norm)
    inner_el, inner_prev = precompute_elapsed_previous(inner_x)
    inner_actual = np.asarray(ds.targets[inner], dtype=np.float32)
    # Strictly fit-frozen THS thresholds (Aug 3-9 only; zero leakage from inner/holdout).
    thresholds = sea.frozen_low_activity_thresholds(ds.targets, ds.target_masks, fit)

    nn.set_deterministic_seed(seed + cand_idx * 10_000)
    model = nn.build_model(MODEL_NAME, cfg).to(device)
    assert torch.all(model.train_mean == 0.0)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    loader = nn.make_loader(
        (fit_x, fit_el, fit_prev, fit_y, fit_m),
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=seed + cand_idx,
    )

    history: list[dict[str, object]] = []
    best: tuple[float, float, int] | None = None
    selected = 0
    started = time.perf_counter()
    print(f"[start] selection seed={seed} cand={cand_idx} ({cfg['name']}) on GPU {gpu}", flush=True)
    for epoch in range(1, MAX_EPOCHS + 1):
        ep_t0 = time.perf_counter()
        train_loss = fast_train_one_epoch(model, loader, opt, device)
        pred_norm = fast_predict_normalized(
            model, inner_x, inner_el, inner_prev, batch_size=BATCH_SIZE, device=device
        )
        pred = nn.inverse_target(pred_norm, norm)
        score = wape(inner_actual, pred)
        ths = float(sea.threshold_hit_score(inner_actual, pred, thresholds)["score"])
        if not (math.isfinite(train_loss) and math.isfinite(score) and math.isfinite(ths)):
            raise RuntimeError(f"Non-finite metric at seed={seed} cand={cand_idx} epoch={epoch}")
        history.append(dict(epoch=epoch, wape=score, ths=ths))
        key = (-score, ths, -epoch)
        if best is None or key > best:
            best, selected = key, epoch
        if epoch == 1 or epoch % 10 == 0 or epoch == selected:
            print(
                f"  seed={seed} cand={cand_idx} ep={epoch:3d} "
                f"wape={score:.5f} ths={ths:.5f} best_ep={selected} ({time.perf_counter()-ep_t0:.1f}s)",
                flush=True,
            )
        if epoch - selected >= PATIENCE:
            break

    assert best is not None
    result = {
        "seed": seed,
        "candidate_index": cand_idx,
        "config": dict(cfg),
        "parameter_count": nn.count_parameters(model),
        "best_epoch": selected,
        "best_inner_macro_indicator_wape": -best[0],
        "best_inner_threshold_hit_score": best[1],
        "epochs_run": len(history),
        "selection_seconds": time.perf_counter() - started,
        "fit_frozen_thresholds": thresholds.tolist(),
        "epoch_reports": history,
    }
    runner.atomic_json(cand_path, result)
    print(
        f"[done] selection seed={seed} cand={cand_idx} ({cfg['name']}) "
        f"best_epoch={selected} wape={-best[0]:.6f} ths={best[1]:.6f} "
        f"in {result['selection_seconds']:.1f}s",
        flush=True,
    )
    return result


def run_refit_worker(
    gpu: int,
    seed: int,
    trials: list[dict[str, object]],
    dataset_dir: Path,
    out: Path,
) -> dict[str, object]:
    """Select best candidate for one seed and refit on August 3-11."""
    torch.set_num_threads(1)
    disable_jit_profiling()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)

    # Preserve candidate order on a remaining tie, matching evaluate_rebuttal_controls.py.
    ordered = sorted(trials, key=lambda x: int(x["candidate_index"]))
    chosen = min(
        ordered,
        key=lambda x: (
            float(x["best_inner_macro_indicator_wape"]),
            -float(x["best_inner_threshold_hit_score"]),
        ),
    )
    cfg = dict(chosen["config"])
    epoch = int(chosen["best_epoch"])

    ckpt_path = out / f"{MODEL_NAME}_{seed}.pt"
    meta_path = ckpt_path.with_suffix(".json")
    if ckpt_path.exists() and meta_path.exists():
        existing = cache.read_json(meta_path)
        if (
            existing.get("selected_config") == cfg
            and existing.get("selected_epoch") == epoch
            and cache.sha(ckpt_path) == existing.get("sha256")
        ):
            print(f"[resume] refit seed={seed} ({cfg['name']} ep={epoch}) verified", flush=True)
            return existing

    ds = nn.load_dataset_cache(dataset_dir)
    fit = ds.indices_for_dates(nn.FIT_DATES)
    inner = ds.indices_for_dates(nn.INNER_DATES)
    test = ds.indices_for_dates(nn.HOLDOUT_DATES)
    train = np.concatenate((fit, inner))

    norm = nn.compute_normalization(ds, train)
    extra, meta = nn.training_augmentation(
        ds,
        train,
        augmentation="mixed",
        requested_rate=0.15,
        seed=seed + nn.FINAL_AUGMENTATION_SEED_OFFSET,
    )
    check_view(meta, MODEL_NAME, seed, "final_train")
    train_x, train_y, train_m = nn.prepared_tensors(ds, train, norm, additional_missing=extra)
    train_el, train_prev = precompute_elapsed_previous(train_x)

    # Match nn.train_final_model deterministic seeding & loader seeding exactly.
    nn.set_deterministic_seed(seed + 1_000_000)
    model = nn.build_model(MODEL_NAME, cfg).to(device)
    assert torch.all(model.train_mean == 0.0)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )
    loader = nn.make_loader(
        (train_x, train_el, train_prev, train_y, train_m),
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=seed + 1_000_000,
    )

    print(
        f"[start] refit seed={seed} config={cfg['name']} epochs={epoch} on GPU {gpu}",
        flush=True,
    )
    started = time.perf_counter()
    epoch_losses: list[float] = []
    for ep in range(1, epoch + 1):
        loss = fast_train_one_epoch(model, loader, opt, device)
        if not math.isfinite(loss):
            raise RuntimeError(f"Non-finite refit loss at seed={seed} ep={ep}")
        epoch_losses.append(loss)
        if ep == 1 or ep % 15 == 0 or ep == epoch:
            print(
                f"  refit seed={seed} ep={ep:3d}/{epoch} loss={loss:.5f} "
                f"elapsed={time.perf_counter()-started:.1f}s",
                flush=True,
            )
    torch.cuda.synchronize(device)
    refit_seconds = time.perf_counter() - started

    # Sanity check clean holdout predictions of single member.
    holdout_x = nn.prepared_inputs(ds, test, norm)
    holdout_el, holdout_prev = precompute_elapsed_previous(holdout_x)
    member_pred = nn.inverse_target(
        fast_predict_normalized(
            model, holdout_x, holdout_el, holdout_prev, batch_size=BATCH_SIZE, device=device
        ),
        norm,
    )
    if not np.isfinite(member_pred).all() or np.any(member_pred <= 0.0):
        raise RuntimeError(f"Invalid holdout predictions for seed={seed}")
    member_clean_wape = wape(np.asarray(ds.targets[test], dtype=np.float32), member_pred)

    torch.save(
        {"weights": model.cpu().state_dict(), "aux": asdict(norm), "config": cfg},
        ckpt_path,
    )
    compact_candidates = [
        {
            "config": t["config"],
            "best_epoch": t["best_epoch"],
            "best_inner_macro_indicator_wape": t["best_inner_macro_indicator_wape"],
            "best_inner_threshold_hit_score": t["best_inner_threshold_hit_score"],
            "epoch_reports": t["epoch_reports"],
        }
        for t in ordered
    ]
    report = {
        "model": MODEL_NAME,
        "seed": seed,
        "selected_config": cfg,
        "selected_epoch": epoch,
        "parameter_count": nn.count_parameters(model),
        "refit_seconds": refit_seconds,
        "member_clean_holdout_wape": member_clean_wape,
        "final_epoch_loss": epoch_losses[-1],
        "candidates": compact_candidates,
        "sha256": cache.sha(ckpt_path),
    }
    runner.atomic_json(meta_path, report)
    print(
        f"[done] refit seed={seed} ({cfg['name']} ep={epoch}) "
        f"clean_wape={member_clean_wape:.6f} in {refit_seconds:.1f}s",
        flush=True,
    )
    return report


# ---------------------------------------------------------------------------
# Phase 2: Scoring helpers (8-condition WAPE + MCAR replay)
# ---------------------------------------------------------------------------

def mcar_reference(
    protocol: dict[str, object],
    data: SimpleNamespace,
    device: torch.device,
) -> tuple[list[dict[str, object]], list[np.ndarray], float]:
    """Replay A6 on the five archived MCAR masks outside the seven-condition cache."""
    table = "comparative_missingness_by_seed.csv"
    manifest = {x["path"]: x["sha256"] for x in cache.read_json(cache.OLD / "manifest.json")}
    assert cache.sha(cache.OLD / table) == manifest[table]
    rows = {
        int(r["corruption_seed"]): r
        for r in cache.csv_rows(cache.OLD / table)
        if r["scenario"] == "mcar_0.50" and r["method"] == A6
    }
    assets = protocol["models"][A6]
    for entry in assets["checkpoints"]:
        cache.verify_record(entry)
    ensemble, prior, _ = cache.source.load_a6_ensemble(
        cache.ROOT, cache.ROOT / assets["checkpoint_root"], device
    )
    ids = np.arange(len(data.targets))
    records, predictions = [], []
    max_err = 0.0
    for seed in cache.SEEDS:
        path = cache.TREE / "masks" / f"mcar_0.50_seed{seed}.npy"
        mask = np.load(path).astype(bool)
        digest = cache.source.hash_mask(mask)
        assert digest == rows[seed]["mask_sha256"]
        _, tensors = runner.make_eval_tensors(data, ids, prior, additional_missing=mask)
        p = cache.source.predict_sea_ensemble(ensemble, tensors, device, 128)
        err = abs(wape(data.targets, p) - float(rows[seed]["macro_wape"]))
        assert err < cache.source.ORIGINAL_METRIC_ABS_TOLERANCE, f"MCAR A6 error {err}"
        max_err = max(max_err, err)
        records.append(
            dict(
                scenario="mcar_0.50",
                corruption_seed=seed,
                mask_sha256=digest,
                cache=cache.record(path),
            )
        )
        predictions.append(p)
    return records, predictions, max_err


def cached_forecasts(
    protocol: dict[str, object],
    model_key: str,
    scenario: str,
    items: list[dict[str, object]],
) -> list[np.ndarray]:
    reference: list[np.ndarray] = []
    for item in items:
        path = cache.OUTPUT / "predictions" / model_key / f"{scenario}_seed{item['corruption_seed']}.json"
        row = cache.read_json(path)
        assert row["protocol_fingerprint"] == protocol["fingerprint"]
        assert row["mask_sha256"] == item["mask_sha256"]
        reference.append(np.load(cache.verify_record(row["prediction"])))
    return reference


def load_saved_ensemble(
    directory: Path,
    name: str,
    device: torch.device,
) -> tuple[list[torch.nn.Module], object, list[list[object]], list[dict[str, object]]]:
    models: list[torch.nn.Module] = []
    selected: list[list[object]] = []
    ckpt_records: list[dict[str, object]] = []
    aux = None
    for seed in SEEDS:
        path = directory / f"{name}_{seed}.pt"
        run = cache.read_json(path.with_suffix(".json"))
        digest = cache.sha(path)
        assert digest == run["sha256"], f"SHA256 mismatch for {path}"
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if name == "static":
            model = runner.model_from_config(STATIC, ckpt["config"])
        else:
            model = nn.build_model(name, ckpt["config"])
        model.load_state_dict(ckpt["weights"])
        models.append(model.to(device).eval())
        if seed == SEEDS[0]:
            aux = ckpt["aux"]
        elif name == "static":
            assert_arrays_equal(aux, ckpt["aux"], f"static aux seed {seed}")
        else:
            assert aux == ckpt["aux"]
        selected.append([seed, ckpt["config"]["name"], int(run["selected_epoch"])])
        ckpt_records.append(
            {
                "seed": seed,
                "path": str(path.relative_to(cache.ROOT)),
                "sha256": digest,
                "config": ckpt["config"]["name"],
                "selected_epoch": int(run["selected_epoch"]),
            }
        )
    return models, aux, selected, ckpt_records


def score_grud_mask_worker(
    gpu: int,
    out: Path,
    protocol: dict[str, object],
    mask_items: list[dict[str, object]],
    verify_vanilla_digests: set[str],
) -> tuple[dict[str, np.ndarray], dict[str, dict[str, float]]]:
    """Score a subset of distinct masks for the 5-member GRU-D ensemble on one GPU."""
    torch.set_num_threads(1)
    disable_jit_profiling()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    data = SimpleNamespace(
        **{
            ("targets" if k == "actual" else k): np.load(cache.verify_record(v))
            for k, v in protocol["inputs"].items()
        }
    )
    ids = np.arange(len(data.targets))
    models, aux, _, _ = load_saved_ensemble(out, MODEL_NAME, device)
    norm = nn.Normalization(**aux)

    views: dict[str, np.ndarray] = {}
    vanilla_checks: dict[str, dict[str, float]] = {}
    for item in mask_items:
        digest = item["mask_sha256"]
        extra = np.load(cache.verify_record(item["cache"])).astype(bool)
        assert cache.source.hash_mask(extra) == digest
        x = nn.prepared_inputs(data, ids, norm, additional_missing=extra)
        p = fast_predict_grud_ensemble(models, x, norm, device, BATCH_SIZE)
        if not np.isfinite(p).all() or np.any(p <= 0.0):
            raise RuntimeError(f"Non-finite or non-positive prediction on mask {digest}")
        fast_wape = wape(data.targets, p)
        if digest in verify_vanilla_digests:
            p_ref = cache.source.predict_neural_ensemble(models, x, norm, device, BATCH_SIZE)
            ref_wape = wape(data.targets, p_ref)
            max_diff = float(np.max(np.abs(p.astype(np.float64) - p_ref.astype(np.float64))))
            wape_diff = abs(fast_wape - ref_wape)
            if max_diff > 1e-4 or wape_diff > 1e-6:
                raise RuntimeError(
                    f"Vanilla vs fast GRU-D scoring mismatch on {item['scenario']}: "
                    f"max_diff={max_diff}, wape_diff={wape_diff}"
                )
            vanilla_checks[item["scenario"]] = {
                "mask_sha256": digest,
                "max_abs_prediction_diff": max_diff,
                "fast_macro_wape": fast_wape,
                "vanilla_macro_wape": ref_wape,
                "abs_wape_diff": wape_diff,
                "passed": True,
            }
            # Use the unmodified vanilla prediction for verified views (identical within 1e-6).
            p = p_ref
        views[digest] = p
        print(
            f"  [GPU {gpu}] scored GRU-D {item['scenario']} seed={item['corruption_seed']} "
            f"wape={fast_wape:.6f}",
            flush=True,
        )
    return views, vanilla_checks


# ---------------------------------------------------------------------------
# Phase 3: Offline PRB planning-cost proxy C_gamma (Section 5.4, Table 10)
# ---------------------------------------------------------------------------

def evaluate_planning_costs(
    actual_all: np.ndarray,
    cells_all: np.ndarray,
    predictions_by_scenario: dict[str, dict[str, list[np.ndarray]]],
    proposed_key: str,
    baseline_keys: tuple[str, ...],
    scenarios: tuple[str, ...] = PLANNING_SCENARIOS,
    ratios: tuple[float, ...] = PLANNING_RATIOS,
    replicates: int = BOOTSTRAP_REPLICATES,
    bootstrap_seed: int = BOOTSTRAP_SEED,
) -> dict[str, object]:
    """Compute C_gamma (gamma in {1, 3, 9}) and paired 95% cell-cluster CIs.

    Matches ``experiments/analyze_downstream_prb.py`` exactly:
      - Constant 24-hour budget A_{n,q}^{(r,gamma)} = k_gamma-th order statistic
        of the 24 hourly forecasts (no access to target values or masks).
      - Separate normalization for dl_prb (index 2) and ul_prb (index 3),
        equally averaged into macro_prb (C_gamma), averaged across the five
        fixed corruption seeds (142..146).
      - 5,000 paired whole-cell bootstrap draws over the 727 eligible cells
        with seed 42 (exact draw matrix hash checked against archived Table 10).
    """
    y_prb = np.asarray(actual_all[:, :, (2, 3)], dtype=np.float64)
    ids = np.asarray(cells_all).astype(str)
    methods = (proposed_key, *baseline_keys)

    labels: list[tuple[str, str, float]] = []
    numerators: list[np.ndarray] = []
    ref: dict[str, np.ndarray] | None = None

    for scenario in scenarios:
        for method in methods:
            preds = predictions_by_scenario[scenario][method]
            if len(preds) != len(cache.SEEDS):
                raise ValueError(f"Expected 5 corruption views for {scenario}/{method}")
            for ratio in ratios:
                views: list[np.ndarray] = []
                # Cache identical arrays (clean, deterministic tail) by object identity.
                local_cache: dict[int, dict[str, np.ndarray]] = {}
                for pred in preds:
                    obj_id = id(pred)
                    if obj_id not in local_cache:
                        local_cache[obj_id] = prb.cell_statistics(
                            y_prb, pred[:, :, (2, 3)], ids, ratio
                        )
                    st = local_cache[obj_id]
                    if ref is None:
                        ref = {k: st[k] for k in ("cells", "denominator", "observed_count")}
                    for k in ref:
                        if not np.array_equal(ref[k], st[k]):
                            raise ValueError("Scoring population mismatch in planning cost")
                    views.append(np.stack([st[k] for k in prb.NUMERATORS], axis=-1))
                labels.append((scenario, method, ratio))
                numerators.append(np.mean(views, axis=0, dtype=np.float64))

    assert ref is not None
    numerator = np.stack(numerators)
    eligible = np.any(ref["observed_count"] > 0, axis=1)
    if np.any(ref["denominator"][~eligible]) or np.any(numerator[:, ~eligible]):
        raise ValueError("Excluded cells contributed to planning-cost numerator/denominator")
    eligible_cells = ref["cells"][eligible]
    assert len(eligible_cells) == EXPECTED_CLUSTERS
    numerator = numerator[:, eligible]
    denominator = ref["denominator"][eligible]
    count = ref["observed_count"][eligible]
    ratio_vec = np.asarray([x[2] for x in labels], dtype=np.float64)

    point = prb.scored(
        numerator.sum(axis=1)[None],
        denominator.sum(axis=0)[None],
        count.sum(axis=0)[None],
        ratio_vec,
    )[0]

    rng = np.random.default_rng(bootstrap_seed)
    counts = np.zeros((replicates, len(eligible_cells)), dtype=np.float64)
    for b in range(replicates):
        counts[b] = np.bincount(
            rng.integers(0, len(eligible_cells), size=len(eligible_cells)),
            minlength=len(eligible_cells),
        )
    counts_sha = hashlib.sha256(counts.astype(np.int32).tobytes()).hexdigest()
    assert counts_sha == EXPECTED_BOOTSTRAP_COUNTS_SHA256, (
        f"Bootstrap draw hash mismatch: {counts_sha} != {EXPECTED_BOOTSTRAP_COUNTS_SHA256}"
    )

    flat = numerator.transpose(1, 0, 2, 3).reshape(len(eligible_cells), -1)
    total = (counts @ flat).reshape(replicates, len(labels), 2, len(prb.NUMERATORS))
    boot = prb.scored(total, counts @ denominator, counts @ count, ratio_vec)
    lower, upper = np.quantile(boot, [0.025, 0.975], axis=0)

    by_label = {key: i for i, key in enumerate(labels)}
    macro_q = 2  # prb.RESOURCES == ("dl_prb", "ul_prb", "macro_prb")
    cost_k = 3   # prb.METRICS == ("under_ratio", "over_ratio", "shortfall_hour_fraction", "cost", "mean_budget")

    out_results: dict[str, dict[str, object]] = {}
    for scenario in scenarios:
        out_results[scenario] = {}
        for ratio in ratios:
            rk = f"gamma_{int(ratio)}"
            wi = by_label[(scenario, proposed_key, ratio)]
            entry: dict[str, object] = {
                "gamma": ratio,
                "order_statistic_1_based": int(math.ceil(24 * ratio / (1.0 + ratio))),
                proposed_key: {
                    "cost": float(point[wi, macro_q, cost_k]),
                    "ci_low": float(lower[wi, macro_q, cost_k]),
                    "ci_high": float(upper[wi, macro_q, cost_k]),
                    "under_ratio": float(point[wi, macro_q, 0]),
                    "over_ratio": float(point[wi, macro_q, 1]),
                    "shortfall_hour_fraction": float(point[wi, macro_q, 2]),
                },
                "baselines": {},
            }
            for base in baseline_keys:
                mi = by_label[(scenario, base, ratio)]
                diff_draws = boot[:, wi, macro_q, cost_k] - boot[:, mi, macro_q, cost_k]
                d_lo, d_hi = np.quantile(diff_draws, [0.025, 0.975])
                p_val = float(point[wi, macro_q, cost_k])
                b_val = float(point[mi, macro_q, cost_k])
                diff = p_val - b_val
                entry["baselines"][base] = {
                    "baseline_cost": b_val,
                    "baseline_ci_low": float(lower[mi, macro_q, cost_k]),
                    "baseline_ci_high": float(upper[mi, macro_q, cost_k]),
                    "delta_proposed_minus_baseline": diff,
                    "delta_ci_low": float(d_lo),
                    "delta_ci_high": float(d_hi),
                    "relative_difference_percent": 100.0 * diff / b_val if b_val else None,
                    "baseline_under_ratio": float(point[mi, macro_q, 0]),
                    "baseline_over_ratio": float(point[mi, macro_q, 1]),
                    "baseline_shortfall_hour_fraction": float(point[mi, macro_q, 2]),
                }
            out_results[scenario][rk] = entry

    return {
        "clusters": int(len(eligible_cells)),
        "excluded_cells": ref["cells"][~eligible].tolist(),
        "replicates": replicates,
        "bootstrap_seed": bootstrap_seed,
        "bootstrap_counts_sha256": counts_sha,
        "results": out_results,
    }


def verify_planning_cost_against_table10(
    protocol: dict[str, object],
    data: SimpleNamespace,
) -> dict[str, object]:
    """Verify our C_gamma + bootstrap implementation against archived Table 10 CSVs."""
    orig_baselines = ("dlinear_aug", "patchtst_aug", "grud_direct_aug")
    preds_by_scenario: dict[str, dict[str, list[np.ndarray]]] = {}
    for scenario in PLANNING_SCENARIOS:
        items = [m for m in protocol["masks"] if m["scenario"] == scenario]
        assert [m["corruption_seed"] for m in items] == list(cache.SEEDS)
        preds_by_scenario[scenario] = {}
        for method in (A6, *orig_baselines):
            preds_by_scenario[scenario][method] = cached_forecasts(
                protocol, method, scenario, items
            )

    computed = evaluate_planning_costs(
        data.targets,
        data.cells,
        preds_by_scenario,
        proposed_key=A6,
        baseline_keys=orig_baselines,
    )

    # Compare every single point estimate and 95% CI against archived downstream_prb_20261019 CSVs.
    paired_rows = {
        (r["scenario"], float(r["shortage_cost"]), r["baseline"]): r
        for r in cache.csv_rows(DOWNSTREAM_PRB_DIR / "paired_metrics.csv")
        if r["resource"] == "macro_prb" and r["metric"] == "cost"
    }
    score_rows = {
        (r["scenario"], float(r["shortage_cost"]), r["method"]): r
        for r in cache.csv_rows(DOWNSTREAM_PRB_DIR / "scores.csv")
        if r["resource"] == "macro_prb"
    }

    max_point_diff = 0.0
    max_ci_diff = 0.0
    checked_pairs = 0
    sample_spot_check = None
    for scenario in PLANNING_SCENARIOS:
        for ratio in PLANNING_RATIOS:
            rk = f"gamma_{int(ratio)}"
            block = computed["results"][scenario][rk]
            ref_a6 = score_rows[(scenario, ratio, A6)]
            max_point_diff = max(
                max_point_diff, abs(block[A6]["cost"] - float(ref_a6["cost"]))
            )
            max_ci_diff = max(
                max_ci_diff,
                abs(block[A6]["ci_low"] - float(ref_a6["cost_ci_low"])),
                abs(block[A6]["ci_high"] - float(ref_a6["cost_ci_high"])),
            )
            for base in orig_baselines:
                ref_p = paired_rows[(scenario, ratio, base)]
                got = block["baselines"][base]
                max_point_diff = max(
                    max_point_diff,
                    abs(got["baseline_cost"] - float(ref_p["baseline_value"])),
                    abs(got["delta_proposed_minus_baseline"] - float(ref_p["difference"])),
                )
                max_ci_diff = max(
                    max_ci_diff,
                    abs(got["delta_ci_low"] - float(ref_p["ci_low"])),
                    abs(got["delta_ci_high"] - float(ref_p["ci_high"])),
                )
                checked_pairs += 1
                if scenario == "block_0.50" and ratio == 3.0 and base == "dlinear_aug":
                    sample_spot_check = {
                        "scenario": scenario,
                        "gamma": ratio,
                        "baseline": base,
                        "wlcr_sea_cost": block[A6]["cost"],
                        "baseline_cost": got["baseline_cost"],
                        "delta": got["delta_proposed_minus_baseline"],
                        "delta_ci": [got["delta_ci_low"], got["delta_ci_high"]],
                        "archived_table10_delta": float(ref_p["difference"]),
                        "archived_table10_ci": [
                            float(ref_p["ci_low"]),
                            float(ref_p["ci_high"]),
                        ],
                    }

    if max_point_diff > 1e-12 or max_ci_diff > 1e-12:
        raise RuntimeError(
            f"Table 10 planning-cost verification failed: "
            f"point_diff={max_point_diff}, ci_diff={max_ci_diff}"
        )
    return {
        "reference_dir": str(DOWNSTREAM_PRB_DIR.relative_to(cache.ROOT)),
        "checked_table10_paired_entries": checked_pairs,
        "bootstrap_counts_sha256": computed["bootstrap_counts_sha256"],
        "max_abs_point_diff": max_point_diff,
        "max_abs_ci_diff": max_ci_diff,
        "tolerance": 1e-12,
        "spot_check_block50_gamma3_dlinear": sample_spot_check,
        "passed": True,
    }


def score_rebuttal_controls_for_planning(
    protocol: dict[str, object],
    data: SimpleNamespace,
    controls_dir: Path,
    device: torch.device,
) -> tuple[
    dict[str, dict[str, list[np.ndarray]]],
    dict[str, list[dict[str, object]]],
    dict[str, float],
]:
    """Load read-only WAPE-reselected DLinear/PatchTST/Static checkpoints & verify WAPE."""
    ref_summary = cache.read_json(controls_dir / "summary.json")
    ids = np.arange(len(data.targets))

    planning_masks: list[dict[str, object]] = []
    for scenario in PLANNING_SCENARIOS:
        items = [m for m in protocol["masks"] if m["scenario"] == scenario]
        assert [m["corruption_seed"] for m in items] == list(cache.SEEDS)
        planning_masks.extend(items)

    # Deduplicate masks by SHA256.
    unique_masks: dict[str, dict[str, object]] = {}
    for item in planning_masks:
        unique_masks.setdefault(item["mask_sha256"], item)

    preds_by_scenario: dict[str, dict[str, list[np.ndarray]]] = {
        sc: {} for sc in PLANNING_SCENARIOS
    }
    ckpt_records: dict[str, list[dict[str, object]]] = {}
    max_wape_replay_diff: dict[str, float] = {}

    for name in ("dlinear", "patchtst", "static"):
        models, aux, _, records = load_saved_ensemble(controls_dir, name, device)
        ckpt_records[name] = records
        by_digest: dict[str, np.ndarray] = {}
        for digest, item in unique_masks.items():
            extra = np.load(cache.verify_record(item["cache"])).astype(bool)
            assert cache.source.hash_mask(extra) == digest
            if name == "static":
                _, tensors = runner.make_eval_tensors(data, ids, aux, additional_missing=extra)
                p = cache.source.predict_sea_ensemble(models, tensors, device, 256)
            else:
                norm = nn.Normalization(**aux)
                x = nn.prepared_inputs(data, ids, norm, additional_missing=extra)
                p = cache.source.predict_neural_ensemble(models, x, norm, device, 128)
            wape(data.targets, p)
            by_digest[digest] = p

        worst_diff = 0.0
        for scenario in PLANNING_SCENARIOS:
            items = [m for m in protocol["masks"] if m["scenario"] == scenario]
            sc_preds = [by_digest[item["mask_sha256"]] for item in items]
            preds_by_scenario[scenario][f"{name}_wape"] = sc_preds
            got_wape = float(np.mean([wape(data.targets, p) for p in sc_preds]))
            ref_wape = float(ref_summary["results"][scenario][name]["point_baseline_macro_wape_mean"])
            diff = abs(got_wape - ref_wape)
            if diff > 1e-6:
                raise RuntimeError(
                    f"Rebuttal control WAPE replay mismatch for {name}/{scenario}: "
                    f"got={got_wape}, ref={ref_wape}, diff={diff}"
                )
            worst_diff = max(worst_diff, diff)
        max_wape_replay_diff[name] = worst_diff
        print(
            f"[verified] loaded {name} from {controls_dir.name} "
            f"(max WAPE replay diff={worst_diff:.2e})",
            flush=True,
        )
    return preds_by_scenario, ckpt_records, max_wape_replay_diff


# ---------------------------------------------------------------------------
# End-to-end orchestration
# ---------------------------------------------------------------------------

def score_all(
    out: Path,
    protocol: dict[str, object],
    data: SimpleNamespace,
    gpus: list[int],
    controls_dir: Path,
    fast_equiv_report: dict[str, float],
) -> None:
    primary_device = torch.device(f"cuda:{gpus[0]}")
    torch.cuda.set_device(primary_device)

    # 1. Verify planning-cost implementation against archived Table 10 first.
    print("=== Verifying planning-cost C_gamma implementation against Table 10 ===", flush=True)
    table10_verif = verify_planning_cost_against_table10(protocol, data)
    print(
        f"[verified] Table 10 ({table10_verif['checked_table10_paired_entries']} entries): "
        f"max_point_diff={table10_verif['max_abs_point_diff']:.2e}, "
        f"max_ci_diff={table10_verif['max_abs_ci_diff']:.2e}",
        flush=True,
    )

    # 2. Load & verify A6 MCAR reference and collect all 8 condition masks.
    print("=== Verifying A6_mixed_aug 50% MCAR reference on GPU ===", flush=True)
    extra_masks, mcar_predictions, mcar_a6_max_err = mcar_reference(
        protocol, data, primary_device
    )
    all_masks = list(protocol["masks"]) + extra_masks

    # Deduplicate all 28 distinct masks across the 8 conditions.
    unique_items: list[dict[str, object]] = []
    seen_digests: set[str] = set()
    for item in all_masks:
        if item["mask_sha256"] not in seen_digests:
            seen_digests.add(item["mask_sha256"])
            unique_items.append(item)

    # Verify vanilla vs fast GRU-D equivalence on full clean holdout (and 50% block seed 142).
    verify_digests = {
        next(m["mask_sha256"] for m in unique_items if m["scenario"] == "clean"),
        next(
            m["mask_sha256"]
            for m in unique_items
            if m["scenario"] == "block_0.50" and m["corruption_seed"] == 142
        ),
    }

    # 3. Score GRU-D-Direct-Aug (WAPE-reselected) across all 28 distinct masks in parallel on gpus.
    print(
        f"=== Scoring GRU-D-Direct-Aug 5-member ensemble across {len(unique_items)} distinct masks "
        f"on GPUs {gpus} ===",
        flush=True,
    )
    grud_views: dict[str, np.ndarray] = {}
    vanilla_scoring_checks: dict[str, dict[str, float]] = {}
    with ProcessPoolExecutor(
        max_workers=len(gpus), mp_context=mp.get_context("spawn")
    ) as pool:
        futs = [
            pool.submit(
                score_grud_mask_worker,
                gpu,
                out,
                protocol,
                unique_items[i :: len(gpus)],
                verify_digests,
            )
            for i, gpu in enumerate(gpus)
        ]
        for fut in futs:
            part_views, part_checks = fut.result()
            grud_views.update(part_views)
            vanilla_scoring_checks.update(part_checks)

    assert len(grud_views) == len(unique_items)

    # Load GRU-D checkpoint metadata & selected configs/epochs.
    _, _, selected_grud, grud_ckpt_records = load_saved_ensemble(
        out, MODEL_NAME, torch.device("cpu")
    )

    # 4. Run 5,000 paired cell-cluster bootstrap across all 8 conditions against A6_mixed_aug.
    print("=== Computing 8-condition paired cell-cluster bootstrap (5,000 reps, seed 42) ===", flush=True)
    ref_controls_summary = cache.read_json(controls_dir / "summary.json")
    wape_results: dict[str, dict[str, object]] = {}
    a6_reference_max_diff = 0.0
    planning_preds: dict[str, dict[str, list[np.ndarray]]] = {
        sc: {} for sc in PLANNING_SCENARIOS
    }

    for scenario in dict.fromkeys(m["scenario"] for m in all_masks):
        items = [m for m in all_masks if m["scenario"] == scenario]
        assert [m["corruption_seed"] for m in items] == list(cache.SEEDS)
        if scenario == "mcar_0.50":
            reference = mcar_predictions
        else:
            reference = cached_forecasts(protocol, A6, scenario, items)
        preds = [grud_views[item["mask_sha256"]] for item in items]
        if scenario in planning_preds:
            planning_preds[scenario][A6] = reference
            planning_preds[scenario]["grud_direct_wape"] = preds

        # Identical masks for clean and deterministic tail loss need just one entry,
        # matching evaluate_rebuttal_controls.py line 239-243 exactly.
        n = len({item["mask_sha256"] for item in items})
        assert n in (1, 5)
        pair = stats.paired_multi_seed_cell_cluster_bootstrap(
            data.targets,
            reference[:n],
            preds[:n],
            data.cells,
            corruption_seeds=cache.SEEDS[:n],
            replicates=BOOTSTRAP_REPLICATES,
            seed=BOOTSTRAP_SEED,
        )
        assert pair["clusters"] == EXPECTED_CLUSTERS

        # Cross-check A6_mixed_aug reference WAPE against rebuttal_20261216/summary.json.
        expected_a6 = float(
            ref_controls_summary["results"][scenario]["dlinear"][
                "point_proposed_macro_wape_mean"
            ]
        )
        a6_diff = abs(float(pair["point_proposed_macro_wape_mean"]) - expected_a6)
        assert a6_diff < 1e-12, f"A6 reference WAPE mismatch on {scenario}: {a6_diff}"
        a6_reference_max_diff = max(a6_reference_max_diff, a6_diff)

        wape_results[scenario] = {
            "grud_direct": {
                k: pair[k]
                for k in (
                    "point_proposed_macro_wape_mean",
                    "point_baseline_macro_wape_mean",
                    "delta_proposed_minus_baseline_mean",
                    "ci_low",
                    "ci_high",
                    "probability_delta_below_zero",
                )
            },
            "corruption_seed_count_distinct": n,
            "mask_sha256": [item["mask_sha256"] for item in items],
        }
        r = wape_results[scenario]["grud_direct"]
        print(
            f"  {scenario:20s} WLCR-SEA={r['point_proposed_macro_wape_mean']:.5f} "
            f"GRU-D-WAPE={r['point_baseline_macro_wape_mean']:.5f} "
            f"delta={r['delta_proposed_minus_baseline_mean']:+.5f} "
            f"[{r['ci_low']:+.5f}, {r['ci_high']:+.5f}]",
            flush=True,
        )

    # 5. Secondary check: Planning-cost proxy C_gamma for WAPE-reselected controls.
    print("=== Computing offline PRB planning-cost proxy C_gamma for WAPE-reselected controls ===", flush=True)
    ctrl_preds, ctrl_ckpts, ctrl_wape_diffs = score_rebuttal_controls_for_planning(
        protocol, data, controls_dir, primary_device
    )
    for scenario in PLANNING_SCENARIOS:
        planning_preds[scenario].update(ctrl_preds[scenario])

    reselected_baselines = ("dlinear_wape", "patchtst_wape", "grud_direct_wape", "static_wape")
    planning_wape = evaluate_planning_costs(
        data.targets,
        data.cells,
        planning_preds,
        proposed_key=A6,
        baseline_keys=reselected_baselines,
    )
    for scenario in PLANNING_SCENARIOS:
        for ratio in PLANNING_RATIOS:
            blk = planning_wape["results"][scenario][f"gamma_{int(ratio)}"]
            w_cost = blk[A6]["cost"]
            parts = []
            for b in reselected_baselines:
                bd = blk["baselines"][b]
                parts.append(
                    f"{b}={bd['baseline_cost']:.4f} "
                    f"(d={bd['delta_proposed_minus_baseline']:+.5f} "
                    f"[{bd['delta_ci_low']:+.5f},{bd['delta_ci_high']:+.5f}])"
                )
            print(
                f"  C_{int(ratio)} {scenario:18s} WLCR={w_cost:.4f} | " + " | ".join(parts),
                flush=True,
            )

    # 6. Assemble self-documenting summary.json.
    per_seed_details = {}
    for seed in SEEDS:
        run_meta = cache.read_json(out / f"{MODEL_NAME}_{seed}.json")
        per_seed_details[str(seed)] = {
            "selected_config": run_meta["selected_config"],
            "selected_epoch": run_meta["selected_epoch"],
            "parameter_count": run_meta.get("parameter_count"),
            "member_clean_holdout_wape": run_meta.get("member_clean_holdout_wape"),
            "checkpoint_sha256": run_meta["sha256"],
            "candidate_best_summary": [
                {
                    "config_name": c["config"]["name"],
                    "best_epoch": c["best_epoch"],
                    "best_inner_macro_indicator_wape": c["best_inner_macro_indicator_wape"],
                    "best_inner_threshold_hit_score": c["best_inner_threshold_hit_score"],
                }
                for c in run_meta["candidates"]
            ],
        }

    summary = {
        "evaluation": "exploratory, 2024-08-12 through 2024-08-18",
        "experiment": "GRU-D-Direct-Aug post hoc WAPE reselection + WAPE-reselected PRB planning cost C_gamma",
        "source_protocol_fingerprint": protocol["fingerprint"],
        "train_sha256": protocol["train"]["sha256"],
        "finals_test_opened": False,
        "selection_rule": "inner macro WAPE on 2024-08-10..11 (lower better), tie-break by fit-frozen THS (higher better), then earlier epoch, then candidate order",
        "training_protocol": {
            "model": MODEL_NAME,
            "augmentation": "mixed",
            "augmentation_rate": 0.15,
            "fit_dates": [str(d) for d in nn.FIT_DATES],
            "inner_dates": [str(d) for d in nn.INNER_DATES],
            "final_train_dates": [str(d) for d in (*nn.FIT_DATES, *nn.INNER_DATES)],
            "holdout_dates": [str(d) for d in nn.HOLDOUT_DATES],
            "batch_size": BATCH_SIZE,
            "optimizer": "AdamW",
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "seeds": list(SEEDS),
            "final_augmentation_seed_offset": nn.FINAL_AUGMENTATION_SEED_OFFSET,
            "candidate_configs": list(nn.MODEL_CONFIGS[MODEL_NAME]),
            "augmentation_views_verified_against_A6": True,
            "fit_frozen_ths_thresholds_only": True,
        },
        "model_choices": {MODEL_NAME: selected_grud},
        "per_seed_details": per_seed_details,
        "checkpoints": {
            MODEL_NAME: grud_ckpt_records,
            "rebuttal_20261216_readonly": ctrl_ckpts,
        },
        "verification": {
            "fast_grud_kernel_equivalence": fast_equiv_report,
            "vanilla_vs_fast_holdout_scoring": vanilla_scoring_checks,
            "a6_reference_wape_max_abs_diff": a6_reference_max_diff,
            "mcar_a6_reference_max_abs_diff": mcar_a6_max_err,
            "rebuttal_20261216_wape_replay_max_abs_diff": ctrl_wape_diffs,
            "planning_cost_table10_verification": table10_verif,
        },
        "bootstrap_seed": BOOTSTRAP_SEED,
        "clusters": EXPECTED_CLUSTERS,
        "replicates": BOOTSTRAP_REPLICATES,
        "mcar_mask_sha256": [m["mask_sha256"] for m in extra_masks],
        "mcar_static_backend": "CUDA",
        "results": wape_results,
        "planning_cost_reselected": {
            "scenarios": list(PLANNING_SCENARIOS),
            "ratios": list(PLANNING_RATIOS),
            "proposed": A6,
            "baselines": list(reselected_baselines),
            **planning_wape,
        },
    }
    runner.atomic_json(out / "summary.json", summary)
    print(f"=== Wrote complete summary to {out / 'summary.json'} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/reproduction/rebuttal_20261216_grud"),
    )
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--workers-per-gpu", type=int, default=3)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--dry-run-checks",
        action="store_true",
        help="Verify data/mask hashes, GRU-D kernel equivalence, Table 10 C_gamma, and rebuttal_20261216 checkpoints without training.",
    )
    parser.add_argument(
        "--rebuttal-controls-dir",
        type=Path,
        default=REBUTTAL_CONTROLS_DIR,
    )
    args = parser.parse_args()

    gpus = [int(i) for i in args.devices.split(",") if i.strip()]
    if (
        not gpus
        or len(set(gpus)) != len(gpus)
        or not all(0 <= i < torch.cuda.device_count() for i in gpus)
    ):
        parser.error("List distinct valid CUDA devices")
    if args.workers_per_gpu < 1:
        parser.error("--workers-per-gpu must be >= 1")

    out = args.output.resolve()
    allowed_out = (cache.ROOT / "artifacts/reproduction/rebuttal_20261216_grud").resolve()
    if out != allowed_out and not out.is_relative_to(allowed_out):
        parser.error(f"Keep outputs under {allowed_out}")

    controls_dir = args.rebuttal_controls_dir.resolve(strict=True)
    protocol = cache.read_json(cache.OUTPUT / "protocol.json")
    assert cache.verify_record(protocol["train"]) == nn.resolve_train_path().resolve()

    torch.set_num_threads(1)
    primary_device = torch.device(f"cuda:{gpus[0]}")
    torch.cuda.set_device(primary_device)

    print("=== Verifying fast GRU-D kernel numerical equivalence ===", flush=True)
    fast_equiv = verify_fast_grud_equivalence(primary_device)
    print(f"[verified] fast GRU-D equivalence: {fast_equiv}", flush=True)

    data = SimpleNamespace(
        **{
            ("targets" if k == "actual" else k): np.load(cache.verify_record(v))
            for k, v in protocol["inputs"].items()
        }
    )
    assert_arrays_equal(np.isfinite(data.targets), data.target_masks.astype(bool), "target_masks")

    if args.dry_run_checks:
        print("=== Dry-run: verifying Table 10 planning cost ===", flush=True)
        t10 = verify_planning_cost_against_table10(protocol, data)
        print(f"[verified] Table 10: {json.dumps(t10, indent=2)}", flush=True)
        print("=== Dry-run: verifying rebuttal_20261216 read-only checkpoints ===", flush=True)
        _, _, diffs = score_rebuttal_controls_for_planning(
            protocol, data, controls_dir, primary_device
        )
        print(f"[verified] rebuttal_20261216 WAPE replay max diffs: {diffs}", flush=True)
        print("=== Dry-run: verifying dataset leakage checks & A6 augmentation views ===", flush=True)
        with tempfile.TemporaryDirectory() as directory:
            arrays, _ = nn.build_window_arrays(nn.read_training_series(nn.resolve_train_path()))
            nn.write_dataset_cache(Path(directory), arrays)
            ds = nn.load_dataset_cache(Path(directory))
            nn.leakage_checks(ds)
            fit = ds.indices_for_dates(nn.FIT_DATES)
            inner = ds.indices_for_dates(nn.INNER_DATES)
            holdout = ds.indices_for_dates(nn.HOLDOUT_DATES)
            train = np.concatenate((fit, inner))
            for key, entry in protocol["inputs"].items():
                actual = (
                    holdout
                    if key == "dataset_indices"
                    else getattr(ds, "targets" if key == "actual" else key)[holdout]
                )
                assert_arrays_equal(actual, np.load(cache.verify_record(entry)), f"holdout {key}")
            for seed in SEEDS:
                _, fit_meta = nn.training_augmentation(
                    ds, fit, augmentation="mixed", requested_rate=0.15, seed=seed
                )
                check_view(fit_meta, MODEL_NAME, seed, "fit")
                _, fin_meta = nn.training_augmentation(
                    ds,
                    train,
                    augmentation="mixed",
                    requested_rate=0.15,
                    seed=seed + nn.FINAL_AUGMENTATION_SEED_OFFSET,
                )
                check_view(fin_meta, MODEL_NAME, seed, "final_train")
        print("[verified] ALL dry-run checks passed!", flush=True)
        return

    if not args.score_only:
        if out.exists() and not args.resume:
            parser.error(f"Output directory already exists (use --resume or --score-only): {out}")
        out.mkdir(parents=True, exist_ok=True)
        cand_dir = out / "candidate_trials"
        cand_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as directory:
            dataset_dir = Path(directory)
            arrays, _ = nn.build_window_arrays(nn.read_training_series(nn.resolve_train_path()))
            nn.write_dataset_cache(dataset_dir, arrays)
            ds = nn.load_dataset_cache(dataset_dir)
            nn.leakage_checks(ds)
            holdout = ds.indices_for_dates(nn.HOLDOUT_DATES)
            for key, entry in protocol["inputs"].items():
                actual = (
                    holdout
                    if key == "dataset_indices"
                    else getattr(ds, "targets" if key == "actual" else key)[holdout]
                )
                assert_arrays_equal(actual, np.load(cache.verify_record(entry)), f"holdout {key}")

            # Stage 1: All 10 (seed, candidate) selection runs in parallel across GPUs.
            cand_jobs = [
                (seed, cand_idx)
                for seed in SEEDS
                for cand_idx in range(len(nn.MODEL_CONFIGS[MODEL_NAME]))
            ]
            max_workers = min(len(gpus) * args.workers_per_gpu, len(cand_jobs))
            print(
                f"=== Stage 1: Running {len(cand_jobs)} candidate selection jobs "
                f"across GPUs {gpus} (max_workers={max_workers}) ===",
                flush=True,
            )
            trials_by_seed: dict[int, list[dict[str, object]]] = {s: [] for s in SEEDS}
            with ProcessPoolExecutor(
                max_workers=max_workers, mp_context=mp.get_context("spawn")
            ) as pool:
                future_to_job = {
                    pool.submit(
                        run_candidate_worker,
                        gpus[idx % len(gpus)],
                        seed,
                        cand_idx,
                        dataset_dir,
                        cand_dir,
                    ): (seed, cand_idx)
                    for idx, (seed, cand_idx) in enumerate(cand_jobs)
                }
                for fut in as_completed(future_to_job):
                    res = fut.result()
                    trials_by_seed[int(res["seed"])].append(res)

            # Stage 2: Refit all 5 selected (config, epoch) seeds in parallel across GPUs.
            refit_workers = min(len(gpus) * args.workers_per_gpu, len(SEEDS))
            print(
                f"=== Stage 2: Refitting {len(SEEDS)} selected GRU-D models "
                f"across GPUs {gpus} (max_workers={refit_workers}) ===",
                flush=True,
            )
            with ProcessPoolExecutor(
                max_workers=refit_workers, mp_context=mp.get_context("spawn")
            ) as pool:
                futs = [
                    pool.submit(
                        run_refit_worker,
                        gpus[idx % len(gpus)],
                        seed,
                        trials_by_seed[seed],
                        dataset_dir,
                        out,
                    )
                    for idx, seed in enumerate(SEEDS)
                ]
                for fut in futs:
                    fut.result()

    score_all(out, protocol, data, gpus, controls_dir, fast_equiv)


if __name__ == "__main__":
    main()
