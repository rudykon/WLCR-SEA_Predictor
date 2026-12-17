"""Exploratory, same-week controls requested during review of WLCR-SEA.

From the project root (requires the original data and frozen prediction cache):
  PYTHONPATH=. python3 -B experiments/evaluate_rebuttal_controls.py --output artifacts/reproduction/rebuttal_20261216

Use a fresh output directory for training. With --score-only, the existing 15
checkpoints are verified before rescoring. No original fit or cache is overwritten.
"""
import argparse
import multiprocessing as mp
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

from experiments import cache_downstream_predictions as cache
from experiments import estimate_paired_robustness as stats
from experiments import train_neural_baselines as nn
from experiments import train_wlcr_sea as runner
from experiments import wlcr_sea_model as sea

SEEDS = runner.DEFAULT_SEEDS
METHODS = ("patchtst", "dlinear", "static")
STATIC = replace(sea.VARIANTS["A0_horizon_indicator"],
                 name="static_step_indicator_aug", augmentation="mixed")
A6 = "A6_mixed_aug"


def wape(actual, prediction):
    if prediction.shape != actual.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid forecast")
    y = actual.astype(np.float64)
    return float(np.mean(np.nansum(np.abs(y - prediction), axis=(0, 1)) /
                         np.nansum(np.abs(y), axis=(0, 1))))


def check_view(meta, name, seed, stage):
    expected = cache.read_json(cache.ROOT / cache.MODELS[A6][0] / "job_reports" /
                               f"{A6}_seed{seed}.json")[stage + "_corruption"]
    if any(meta[k] != v for k, v in expected.items()):
        raise ValueError(f"{name} seed {seed}: different {stage} corruption")


def fit_static(dataset, fit, inner, train, test, seed, device):
    def training_view(idx, stage, view_seed):
        prior = sea.training_prior_log(dataset.targets, dataset.target_masks, idx)
        tensors, meta = runner.make_training_tensors(dataset, idx, prior, STATIC, seed=view_seed)
        check_view(meta, "static", seed, stage)
        return prior, tensors

    prior, tensors = training_view(fit, "fit", seed)
    _, validation = runner.make_eval_tensors(dataset, inner, prior)
    thresholds = sea.frozen_low_activity_thresholds(dataset.targets, dataset.target_masks, fit)
    cfg, epoch, trials, _ = runner.select_configuration(
        variant=STATIC, seed=seed, fit_tensors=tensors, inner_tensors=validation,
        inner_actual=dataset.targets[inner], inner_scales=dataset.mase_scales[inner],
        inner_cells=dataset.cells[inner], frozen_thresholds=thresholds, device=device,
        max_epochs=100, patience=10, batch_size=256, smoke=False)
    prior, tensors = training_view(train, "final_train", seed + nn.FINAL_AUGMENTATION_SEED_OFFSET)
    _, inputs = runner.make_eval_tensors(dataset, test, prior)
    model, _, _ = runner.train_final(
        variant=STATIC, config=cfg, seed=seed, epochs=epoch, train_tensors=tensors,
        holdout_tensors=inputs, device=device, batch_size=256, include_audit=False)
    assert runner.count_parameters(model) == 768
    return model, prior, cfg, epoch, trials


def fit_neural(name, dataset, fit, inner, train, test, seed, device):
    def training_view(idx, stage, view_seed):
        norm = nn.compute_normalization(dataset, idx)
        extra, meta = nn.training_augmentation(dataset, idx, augmentation="mixed",
                                               requested_rate=0.15, seed=view_seed)
        check_view(meta, name, seed, stage)
        return norm, nn.prepared_tensors(dataset, idx, norm, additional_missing=extra)

    norm, tensors = training_view(fit, "fit", seed)
    inputs = nn.prepared_inputs(dataset, inner, norm)
    actual = dataset.targets[inner]
    thresholds = sea.frozen_low_activity_thresholds(dataset.targets, dataset.target_masks, fit)
    # Follow the original training loop, replacing both the stopping and ranking keys.
    trials = []
    for i, cfg in enumerate(nn.MODEL_CONFIGS[name]):
        nn.set_deterministic_seed(seed + i * 10_000)
        model = nn.build_model(name, cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"],
                                weight_decay=cfg["weight_decay"])
        loader = nn.make_loader(tensors, batch_size=128, shuffle=True, seed=seed + i)
        history, best, selected = [], None, 0
        for epoch in range(1, 101):
            nn.train_one_epoch(model, loader, opt, device)
            pred = nn.inverse_target(nn.predict_normalized(
                model, inputs, batch_size=128, device=device), norm)
            score = wape(actual, pred)
            ths = float(sea.threshold_hit_score(actual, pred, thresholds)["score"])
            history.append(dict(epoch=epoch, wape=score, ths=ths))
            key = (-score, ths, -epoch)
            if best is None or key > best:
                best, selected = key, epoch
            if epoch - selected >= 10:
                break
        trials.append(dict(config=cfg, best_epoch=selected, best_inner_macro_indicator_wape=-best[0],
                           best_inner_threshold_hit_score=best[1], epoch_reports=history))
    # Preserve candidate order on a remaining tie, as in runner.select_configuration.
    chosen = min(trials, key=lambda x: (x["best_inner_macro_indicator_wape"],
                                        -x["best_inner_threshold_hit_score"]))
    cfg, epoch = chosen["config"], chosen["best_epoch"]
    norm, tensors = training_view(train, "final_train", seed + nn.FINAL_AUGMENTATION_SEED_OFFSET)
    model, _, _ = nn.train_final_model(
        model_name=name, config=cfg, seed=seed, epochs=epoch, train_tensors=tensors,
        holdout_inputs=nn.prepared_inputs(dataset, test, norm), normalization=norm,
        device=device, batch_size=128)
    return model, norm, cfg, epoch, trials


def train_queue(gpu, jobs, dataset_dir, out):
    torch.set_num_threads(1)
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    ds = nn.load_dataset_cache(dataset_dir)
    fit, inner, test = [ds.indices_for_dates(d) for d in (nn.FIT_DATES, nn.INNER_DATES, nn.HOLDOUT_DATES)]
    train = np.concatenate((fit, inner))
    for name, seed in jobs:
        print("Fitting", name, seed, "GPU", gpu, flush=True)
        if name == "static":
            model, aux, cfg, epoch, trials = fit_static(ds, fit, inner, train, test, seed, device)
        else:
            model, aux, cfg, epoch, trials = fit_neural(name, ds, fit, inner, train, test, seed, device)
            aux = asdict(aux)
        path = out / f"{name}_{seed}.pt"
        torch.save({"weights": model.cpu().state_dict(), "aux": aux, "config": cfg}, path)
        runner.atomic_json(path.with_suffix(".json"), dict(
            model=name, seed=seed, selected_config=cfg, selected_epoch=epoch,
            candidates=trials, sha256=cache.sha(path)))
        print("Selected", name, seed, cfg["name"], epoch, flush=True)


def mcar_reference(protocol, data, device):
    """Replay A6 on the five archived MCAR masks outside the seven-condition cache."""
    table = "comparative_missingness_by_seed.csv"
    manifest = {x["path"]: x["sha256"] for x in cache.read_json(cache.OLD / "manifest.json")}
    assert cache.sha(cache.OLD / table) == manifest[table]
    rows = {int(r["corruption_seed"]): r for r in cache.csv_rows(cache.OLD / table)
            if r["scenario"] == "mcar_0.50" and r["method"] == A6}
    assets = protocol["models"][A6]
    for entry in assets["checkpoints"]:
        cache.verify_record(entry)
    ensemble, prior, _ = cache.source.load_a6_ensemble(
        cache.ROOT, cache.ROOT / assets["checkpoint_root"], device)
    ids = np.arange(len(data.targets))
    records, predictions = [], []
    for seed in cache.SEEDS:
        path = cache.TREE / "masks" / f"mcar_0.50_seed{seed}.npy"
        mask = np.load(path).astype(bool)
        digest = cache.source.hash_mask(mask)
        assert digest == rows[seed]["mask_sha256"]
        _, tensors = runner.make_eval_tensors(data, ids, prior, additional_missing=mask)
        p = cache.source.predict_sea_ensemble(ensemble, tensors, device, 128)
        error = abs(wape(data.targets, p) - float(rows[seed]["macro_wape"]))
        assert error < cache.source.ORIGINAL_METRIC_ABS_TOLERANCE
        records.append(dict(scenario="mcar_0.50", corruption_seed=seed,
                            mask_sha256=digest, cache=cache.record(path)))
        predictions.append(p)
    return records, predictions


def cached_forecasts(protocol, scenario, items):
    reference = []
    for item in items:
        path = cache.OUTPUT / "predictions" / A6 / f"{scenario}_seed{item['corruption_seed']}.json"
        row = cache.read_json(path)
        assert row["protocol_fingerprint"] == protocol["fingerprint"]
        assert row["mask_sha256"] == item["mask_sha256"]
        reference.append(np.load(cache.verify_record(row["prediction"])))
    return reference


def score(out, protocol, data, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    ids = np.arange(len(data.targets))
    results, selected, views = {}, {}, {}
    extra_masks, mcar_predictions = mcar_reference(protocol, data, device)
    masks = protocol["masks"] + extra_masks
    for name in METHODS:
        models, selected[name] = [], []
        for seed in SEEDS:
            path = out / f"{name}_{seed}.pt"
            run = cache.read_json(path.with_suffix(".json"))
            assert cache.sha(path) == run["sha256"]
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
                np.testing.assert_array_equal(aux, ckpt["aux"])
            else:
                assert aux == ckpt["aux"]
            selected[name].append([seed, ckpt["config"]["name"], run["selected_epoch"]])
        views[name] = {}
        for item in masks:
            digest = item["mask_sha256"]
            if digest in views[name]:
                continue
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
            views[name][digest] = p
        print("Scored", name, len(views[name]), "distinct masks", flush=True)

    for scenario in dict.fromkeys(m["scenario"] for m in masks):
        items = [m for m in masks if m["scenario"] == scenario]
        assert [m["corruption_seed"] for m in items] == list(cache.SEEDS)
        if scenario == "mcar_0.50":
            reference = mcar_predictions
        else:
            reference = cached_forecasts(protocol, scenario, items)
        results[scenario] = {}
        for name in METHODS:
            preds = [views[name][item["mask_sha256"]] for item in items]
            # Identical masks for clean and deterministic tail loss need just one entry.
            n = len({item["mask_sha256"] for item in items})
            assert n in (1, 5)
            pair = stats.paired_multi_seed_cell_cluster_bootstrap(
                data.targets, reference[:n], preds[:n], data.cells,
                corruption_seeds=cache.SEEDS[:n], replicates=5000, seed=42)
            assert pair["clusters"] == 727
            results[scenario][name] = {k: pair[k] for k in (
                "point_proposed_macro_wape_mean", "point_baseline_macro_wape_mean",
                "delta_proposed_minus_baseline_mean", "ci_low", "ci_high")}
            print(scenario, name, *[round(v, 6) for v in results[scenario][name].values()], flush=True)
    runner.atomic_json(out / "summary.json", dict(
        evaluation="exploratory, 2024-08-12 through 2024-08-18", source=protocol["fingerprint"],
        train_sha256=protocol["train"]["sha256"], selection="inner macro WAPE then fit-frozen THS",
        static_variant=asdict(STATIC), model_choices=selected, bootstrap_seed=42,
        mcar_mask_sha256=[m["mask_sha256"] for m in extra_masks], mcar_static_backend="CUDA",
        clusters=727, replicates=5000, results=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", default="0,1,2,3")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    gpus = [int(i) for i in args.devices.split(",")]
    if len(set(gpus)) != len(gpus) or not all(0 <= i < torch.cuda.device_count() for i in gpus):
        parser.error("List distinct CUDA devices")
    out = args.output.resolve()
    if not out.is_relative_to(cache.ROOT / "artifacts/reproduction"):
        parser.error("Keep outputs under artifacts/reproduction")
    protocol = cache.read_json(cache.OUTPUT / "protocol.json")
    assert cache.verify_record(protocol["train"]) == nn.resolve_train_path().resolve()
    torch.set_num_threads(1)
    if not args.score_only:
        out.mkdir(parents=True, exist_ok=False)
        with tempfile.TemporaryDirectory() as directory:
            arrays, _ = nn.build_window_arrays(nn.read_training_series(nn.resolve_train_path()))
            nn.write_dataset_cache(Path(directory), arrays)
            ds = nn.load_dataset_cache(Path(directory))
            holdout = ds.indices_for_dates(nn.HOLDOUT_DATES)
            for key, entry in protocol["inputs"].items():
                actual = (holdout if key == "dataset_indices" else
                          getattr(ds, "targets" if key == "actual" else key)[holdout])
                np.testing.assert_array_equal(actual, np.load(cache.verify_record(entry)))
            jobs = [(name, seed) for name in METHODS for seed in SEEDS]
            with ProcessPoolExecutor(len(gpus), mp_context=mp.get_context("spawn")) as pool:
                tasks = [pool.submit(train_queue, gpu, jobs[i::len(gpus)], Path(directory), out)
                         for i, gpu in enumerate(gpus)]
                for future in tasks:
                    future.result()
    data = SimpleNamespace(**{("targets" if k == "actual" else k): np.load(cache.verify_record(v))
                                    for k, v in protocol["inputs"].items()})
    np.testing.assert_array_equal(np.isfinite(data.targets), data.target_masks.astype(bool))
    score(out, protocol, data, gpus[0])


if __name__ == "__main__":
    main()
