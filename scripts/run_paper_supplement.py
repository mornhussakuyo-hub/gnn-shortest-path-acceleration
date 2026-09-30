"""Frozen, resumable batch-1/2 supplement; CUDA training, serial CPU timing."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_cost_aware_g4_scores import _load_column, _rank_quality
from scripts.export_cpp_online_benchmark import export_benchmark_input
from scripts.run_cpp_online_benchmark import CITY_CONFIGS
from src.demand_field_data import load_demand_field_dataset
from src.region_selection import select_region_indices

SEEDS = (42, 43, 44)
WEIGHTS = (0.0, 0.1, 0.3)
VARIANTS = {
    "full": (1.0, 1.0, 1.0, 0.1),
    "no_rank": (0.0, 1.0, 1.0, 0.1),
    "no_gain": (1.0, 0.0, 1.0, 0.1),
    "no_budget": (1.0, 1.0, 0.0, 0.1),
    "no_conflict": (1.0, 1.0, 1.0, 0.0),
}


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def base_dir(city):
    return ROOT / ("results/gnn_v2" if city == "porto" else "results/chicago/gnn_v2")


def load_city(city):
    base = base_dir(city)
    dataset = load_demand_field_dataset(base / "demand_field_dataset.npz", base / "demand_field_dataset.json")
    costs = _load_column(base / "region_training_labels.csv", dataset.region_ids, "shortcut_count")
    scores = {
        "z0": _load_column(base / "nbfnet_propagation/train_free_baselines/predictions.csv", dataset.region_ids, "z0_score"),
        "proxy": _load_column(base / "proxy_overlap_group_split/predictions.csv", dataset.region_ids, "proxy_score"),
    }
    return dataset, costs, scores


def budget_select(scores, nodes, costs, cap, k=18):
    if cap <= 0 or not np.isfinite(cap) or np.any(costs < 0) or not np.isfinite(costs).all():
        raise ValueError("invalid shortcut budget/cost")
    if len(scores) != len(nodes) or len(scores) != len(costs) or not np.isfinite(scores).all():
        raise ValueError("unaligned/nonfinite scores")
    selected, covered, total = [], set(), 0.0
    for i in np.argsort(-scores, kind="stable"):
        members = set(map(int, nodes[i]))
        if covered.isdisjoint(members) and total + costs[i] <= cap:
            selected.append(int(i))
            covered.update(members)
            total += costs[i]
            if len(selected) == k:
                break
    return np.asarray(selected, dtype=np.int64)


def choose_cost_weight(scores, costs, nodes, labels, validation, z0):
    # Only the caller-supplied validation labels enter coefficient selection.
    indices = np.flatnonzero(validation)
    k = max(1, round(18 * len(indices) / len(scores)))
    zchosen = select_region_indices(z0[indices], nodes[indices], k, "hard_disjoint")
    cap = float(costs[indices][zchosen].sum())
    rank, cost_rank = _rank_quality(scores), _rank_quality(costs)
    trials = []
    for weight in WEIGHTS:
        adjusted = rank - weight * cost_rank
        chosen = indices[select_region_indices(adjusted[indices], nodes[indices], k, "hard_disjoint")]
        trials.append({"weight": weight, "gain": float(labels[np.sort(chosen)].astype(np.float64).mean()),
                       "cost": float(costs[chosen].sum()), "ids": chosen.tolist()})
    eligible = [row for row in trials if row["cost"] <= cap]
    best = (max(eligible, key=lambda r: (r["gain"], -r["cost"], -r["weight"])) if eligible
            else min(trials, key=lambda r: (r["cost"], -r["gain"], r["weight"])))
    return rank - best["weight"] * cost_rank, {
        "selected_weight": best["weight"], "validation_budget": cap,
        "fallback_minimum_cost": not bool(eligible), "trials": trials,
    }


def check_idle_gpu():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True)
    if result.stdout.strip():
        raise RuntimeError("GPU has another compute process; refusing to compete: " + result.stdout.strip())


def run_step(root, name, command, artifacts=()):
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    done = directory / "done.json"
    if done.exists():
        prior = json.loads(done.read_text())
        if prior["command"] != list(map(str, command)) or any(not Path(p).is_file() or sha(p) != digest for p, digest in prior["artifacts"].items()):
            raise RuntimeError(f"completed step identity mismatch: {name}")
        print(f"SKIP {name}", flush=True)
        return
    if shutil.disk_usage(root).free < 5 * 1024**3:
        raise RuntimeError("less than 5 GiB free; stopped without deleting artifacts")
    if (directory / "run.log").exists():
        raise RuntimeError(f"incomplete step has prior artifacts; archive/review before retrying: {name}")
    started = time.time()
    record = {"step": name, "command": list(map(str, command)), "started": started, "status": "running"}
    write_json(root / "status.json", record)
    print(f"START {name}", flush=True)
    with (directory / "run.log").open("a") as log:
        result = subprocess.run(list(map(str, command)), cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    record.update(returncode=result.returncode, wall_seconds=time.time()-started)
    if result.returncode:
        record["status"] = "failed"
        write_json(root / "status.json", record)
        raise RuntimeError(f"step failed: {name}; see {directory / 'run.log'}")
    record.update(status="complete", artifacts={str(p): sha(p) for p in artifacts})
    write_json(done, record)
    print(f"DONE {name} seconds={record['wall_seconds']:.1f}", flush=True)


def bootstrap_details(details, query_csv, output, reference=None):
    with query_csv.open() as file:
        days = {int(r["query_id"]): int(float(r["timestamp"])) // 86400 for r in csv.DictReader(file)}
    with details.open() as file:
        rows = list(csv.DictReader(file))
    if reference is not None:
        with reference.open() as file:
            reference_rows = list(csv.DictReader(file))
        mapping = {(r["window"], r["query_id"]): r for r in reference_rows}
        if len(mapping) != len(rows) or set(mapping) != {(r["window"], r["query_id"]) for r in rows}:
            raise ValueError("reference query pairs do not align")
        for row in rows:
            other = mapping[(row["window"], row["query_id"])]
            for metric in ("ms", "expanded", "scanned"):
                row[f"baseline_{metric}"] = other[f"indexed_{metric}"]
    result = {"resampling": "UTC-day cluster paired bootstrap; 2000 draws, seed 20260930; repetitions averaged within query", "comparisons": {}}
    for window in sorted({r["window"] for r in rows}):
        subset = [r for r in rows if r["window"] == window]
        groups = np.asarray([days[int(r["query_id"])] for r in subset])
        unique = np.unique(groups)
        metrics = {}
        rng = np.random.default_rng(20260930)
        draws = rng.integers(0, len(unique), size=(2000, len(unique)))
        counts = np.asarray([(groups == day).sum() for day in unique])
        for metric in ("ms", "expanded", "scanned"):
            delta = np.asarray([float(r[f"indexed_{metric}"]) - float(r[f"baseline_{metric}"]) for r in subset])
            sums = np.asarray([delta[groups == day].sum() for day in unique])
            estimates = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
            metrics[metric] = {"mean_difference": float(delta.mean()), "ci95": np.quantile(estimates, [.025, .975]).tolist() if len(unique) >= 2 else None}
        result["comparisons"][window] = {"queries": len(subset), "day_clusters": len(unique),
            "metrics_vs_z0" if reference is not None else "metrics_vs_original": metrics}
    if reference is not None:
        result["reference_details"] = str(reference)
        result["caution"] = "methods timed in separate serial runs; cluster CI excludes between-run system drift"
    write_json(output, result)


def freeze(root, cities):
    paths = [Path(__file__), ROOT / "scripts/train_demand_field_nbfnet.py", ROOT / "scripts/export_g3_full_predictions.py",
             ROOT / "cpp/aic_cpp_online_benchmark.cpp", ROOT / "scripts/export_cpp_online_benchmark.py",
             ROOT / "src/demand_field_nbfnet.py", ROOT / "src/region_selection.py"]
    for city in cities:
        cfg, base = CITY_CONFIGS[city], base_dir(city)
        paths.extend([cfg.node_csv, cfg.edge_csv, cfg.query_csv, cfg.candidates, cfg.current_manifest, cfg.future_manifest,
                      base / "demand_field_dataset.npz", base / "demand_field_dataset.json", base / "region_training_labels.csv",
                      base / "nbfnet_propagation/train_free_baselines/predictions.csv", base / "proxy_overlap_group_split/predictions.csv"])
        for seed in SEEDS:
            paths.extend((base / "nbfnet_propagation/g4_frozen_evaluation").rglob(f"predictions_global_spearman_seed_{seed}.csv"))
    protocol = {
        "schema": "aic.paper_supplement.20260930.v1", "cities": cities, "seeds": SEEDS,
        "loss_order": ["rank", "gain", "budget", "conflict"], "loss_variants": VARIANTS,
        "epochs": 12, "cost_weights": WEIGHTS, "fixed_k": [5, 10, 18], "budget_ratios_to_z0_k18": [.5, 1., 1.5],
        "budget_selection": "descending score, skip conflicting or over-budget candidates; maximum 18 regions",
        "coefficient_selection": "validation-only hard-disjoint K=3 gain under Z0 validation shortcut cost; tie lower cost then lambda; if none eligible choose minimum cost then gain",
        "checkpoint": "existing validation-safe rule held fixed including for no_budget/no_rank; full and leave-one-out all retrained in same current CUDA environment",
        "scope": "conditional effect of loss removal under unchanged checkpoint and hard-disjoint deployment policy, not complete component removal",
        "training": "CUDA FP32, G3 32 layers, lr .005, decay 0, batch 4, residual alpha 1, snapshots epoch 0..12, holdout withheld",
        "timing": "serial C++20 O3; pinned CPU; 2 warmup, 10 repeats, alternating original/index query order; no overlapping training",
        "storage": "actual audit serialization bytes of materialized forward/reverse graph, ids, flags, region membership; original graph separately retained for endpoint access; excludes query workspaces and allocator overhead",
        "cost_accounting": "stage wall time and training logs measured now; historical label-generation/data-preparation cost NOT reconstructed from missing logs; no complete end-to-end claim",
        "statistics": "day-cluster query bootstrap conditional on frozen model and observed window, not seed or timing-noise confidence; old repeated timing counts are not new queries",
        "evaluation_status": "Y/F previously opened; confirmatory ablations, NOT untouched future validation",
        "external_index": {"status": "not_queued", "reason": "RoutingKit integer weights incompatible with frozen floating metric; no silent rounding or homemade implementation labeled mature baseline"},
        "inputs": {str(p.relative_to(ROOT)): sha(p) for p in paths},
    }
    path = root / "protocol.json"
    # JSON normalization makes tuples comparable on resume.
    protocol = json.loads(json.dumps(protocol))
    if path.exists() and json.loads(path.read_text()) != protocol:
        raise RuntimeError("frozen protocol/input changed; use a new run directory")
    write_json(path, protocol)


def train(root, city):
    base = base_dir(city)
    for variant, weights in VARIANTS.items():
        for seed in SEEDS:
            name = f"{city}/train/{variant}_seed{seed}"
            out = root / name
            if not (out / "done.json").exists():
                check_idle_gpu()
            command = [sys.executable, "scripts/train_demand_field_nbfnet.py", "--dataset", base / "demand_field_dataset.npz",
                       "--dataset-manifest", base / "demand_field_dataset.json", "--cost-labels", base / "region_training_labels.csv",
                       "--output-dir", out, "--seeds", seed, "--layers", 32, "--variant", "propagation_doubling",
                       "--propagation-structure", "g3", "--fixed-prior", "z0", "--training-objective", "deployment_aware",
                       "--precision", "fp32", "--device", "cuda", "--learning-rate", .005, "--weight-decay", 0,
                       "--prototype-batch-size", 4, "--max-epochs", 12, "--patience", 12, "--withhold-holdout", "--save-validation-snapshots"]
            for flag, value in zip(("global-rank", "topk-gain", "budget", "conflict"), weights):
                command += [f"--deployment-{flag}-weight", value]
            run_step(root, name, command, [out / "summary.json", out / f"seed_{seed}/training_history.csv"])
            exported = root / city / "predictions" / f"{variant}_seed{seed}"
            with (out / f"seed_{seed}/training_history.csv").open() as file:
                history = list(csv.DictReader(file))
            if len(history) != 13 or any(r["optimizer_step_effective"].lower() not in ("true", "1") for r in history[1:]):
                raise RuntimeError(f"training did not complete all 12 effective steps: {name}")
            if not (out / f"seed_{seed}/model.pt").exists():
                # A validation-safe fallback is an outcome, not a failed experiment.
                summary = json.loads((out / "summary.json").read_text())
                if summary["runs"][0]["diagnostics"]["stopped_reason"] != "no_validation_deployment_safe_checkpoint":
                    raise RuntimeError(f"unexpected missing checkpoint: {name}")
                dataset, _, scores = load_city(city)
                exported.mkdir(parents=True, exist_ok=True)
                with (exported / f"predictions_seed_{seed}.csv").open("w") as file:
                    writer = csv.writer(file)
                    writer.writerow(["region_id", "prediction"])
                    writer.writerows(zip(dataset.region_ids, scores["z0"]))
                write_json(exported / "summary.json", {"fallback": "frozen_z0", "training_summary_sha256": sha(out / "summary.json")})
                continue
            run_step(root, f"{city}/export/{variant}_seed{seed}", [sys.executable, "scripts/export_g3_full_predictions.py",
                     "--dataset", base / "demand_field_dataset.npz", "--dataset-manifest", base / "demand_field_dataset.json",
                     "--runs-root", out, "--seeds", seed, "--expected-training-objective", "deployment_aware", "--output-dir", exported],
                     [exported / f"predictions_seed_{seed}.csv", exported / "summary.json"])


def scores_for_city(root, city, include_trained):
    dataset, costs, scores = load_city(city)
    choices = {}
    for method in ("z0", "proxy"):
        scores[method + "_cost"], choices[method] = choose_cost_weight(scores[method], costs, dataset.region_nodes,
                                    dataset.labels, dataset.split_mask("validation"), scores["z0"])
    write_json(root / city / "coefficient_selection.json", choices)
    for seed in SEEDS:
        matches = sorted((base_dir(city) / "nbfnet_propagation/g4_frozen_evaluation").rglob(f"predictions_global_spearman_seed_{seed}.csv"))
        if not matches or len({sha(p) for p in matches}) != 1:
            raise RuntimeError(f"missing/ambiguous frozen BRIDGE predictions: {city} {seed}")
        scores[f"bridge_seed{seed}"] = _load_column(matches[0], dataset.region_ids, "prediction")
    if include_trained:
        for variant in VARIANTS:
            for seed in SEEDS:
                path = root / city / "predictions" / f"{variant}_seed{seed}" / f"predictions_seed_{seed}.csv"
                scores[f"{variant}_seed{seed}"] = _load_column(path, dataset.region_ids, "prediction")
    return dataset, costs, scores


def evaluate(root, city, binary, cpu):
    cfg = CITY_CONFIGS[city]
    dataset, costs, scores = scores_for_city(root, city, True)
    reference = select_region_indices(scores["z0"], dataset.region_nodes, 18, "hard_disjoint")
    cap = float(costs[reference].sum())
    for method, score in scores.items():
        settings = [(f"k{k}", select_region_indices(score, dataset.region_nodes, k, "hard_disjoint")) for k in (5, 10, 18)]
        settings += [(f"budget{ratio:g}", budget_select(score, dataset.region_nodes, costs, cap * ratio)) for ratio in (.5, 1., 1.5)]
        if method.startswith(("no_rank", "no_gain", "no_budget", "no_conflict")):
            settings = [settings[2]]
        for setting, selected in settings:
            name = f"{city}/online/{method}_{setting}"
            out = root / name
            out.mkdir(parents=True, exist_ok=True)
            if not len(selected):
                raise RuntimeError(f"empty budget selection: {name}")
            selections = out / "selections.csv"
            with selections.open("w") as file:
                writer = csv.writer(file)
                writer.writerow(["method", "k", "rank", "region_id"])
                for rank, index in enumerate(selected, 1):
                    writer.writerow([method, len(selected), rank, int(dataset.region_ids[index])])
            write_json(out / "selection.json", {"setting": setting, "shortcut_cap": cap * float(setting[6:]) if setting.startswith("budget") else None,
                       "shortcut_count": float(costs[selected].sum()), "selected_region_ids": dataset.region_ids[selected].tolist(),
                       "selected_region_count": len(selected), "score_sha256": hashlib.sha256(score.tobytes()).hexdigest()})
            input_path = out / "input.benchmark.bin"
            if not (out / "done.json").exists():
                export_benchmark_input(node_csv=cfg.node_csv, edge_csv=cfg.edge_csv, query_csv=cfg.query_csv,
                    candidate_path=cfg.candidates, current_manifest_path=cfg.current_manifest, future_manifest_path=cfg.future_manifest,
                    selection_paths=(selections,), methods=(method,), k=len(selected), output_path=input_path)
            summary = out / "summary.csv"
            run_step(root, name, ["taskset", "-c", cpu, binary, "--input", input_path, "--output", summary,
                                 "--warmup", 2, "--repetitions", 10, "--details", "--serialize"],
                     [summary, Path(str(summary) + ".details.csv")])
            with summary.open() as file:
                rows = list(csv.DictReader(file))
            if len(rows) != 2 or any(float(r["correctness_rate"]) != 1 or int(r["shortcut_count"]) != int(costs[selected].sum()) for r in rows):
                raise RuntimeError(f"correctness/cost gate failed: {name}")
            bootstrap_details(Path(str(summary) + ".details.csv"), cfg.query_csv, out / "paired_ci.json")
    all_rows = []
    for directory in sorted((root / city / "online").iterdir()):
        selection = json.loads((directory / "selection.json").read_text())
        reference = root / city / "online" / ("z0_" + selection["setting"]) / "summary.csv.details.csv"
        bootstrap_details(directory / "summary.csv.details.csv", cfg.query_csv, directory / "paired_ci_vs_z0.json", reference)
        with (directory / "summary.csv").open() as file:
            for row in csv.DictReader(file):
                row["setting"] = selection["setting"]
                row["total_retained_serialized_bytes"] = int(row["index_bytes"]) + int(row["original_graph_bytes"])
                all_rows.append(row)
    with (root / city / "all_online_results.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    write_json(root / city / "measured_stage_costs.json", {
        "scope": "new train/export/build/query stages only; historical label preparation missing; not full lifecycle amortization",
        "steps": [json.loads(p.read_text()) for sub in ("train", "export") for p in sorted((root / city / sub).glob("*/done.json"))],
    })


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--city", choices=["all", "porto", "chicago"], default="all")
    parser.add_argument("--cpu", type=int, default=10)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / ".runner.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cities = list(CITY_CONFIGS) if args.city == "all" else [args.city]
    freeze(root, cities)
    if args.cpu not in os.sched_getaffinity(0):
        raise RuntimeError("requested timing CPU is not available")
    for city in cities:
        scores_for_city(root, city, False)
    if args.validate_only:
        print("Validated frozen inputs, coefficient selection and protocol; no training/evaluation run.")
        return
    write_json(root / "environment.json", {"git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": sys.executable, "started": time.time(), "cpu": args.cpu})
    binary = root / "benchmark"
    run_step(root, "compile", ["g++", "-std=c++20", "-O3", "cpp/aic_cpp_online_benchmark.cpp", "-o", binary], [binary])
    run_step(root, "cpp_self_test", [binary, "--self-test"])
    try:
        # CUDA jobs finish before serial timing; neither competes with the other.
        for city in cities:
            train(root, city)
        for city in cities:
            evaluate(root, city, binary, args.cpu)
    except Exception as error:
        write_json(root / "failure.json", {"time": time.time(), "error": str(error)})
        raise
    write_json(root / "status.json", {"status": "queued_core_complete", "finished": time.time(),
        "external_index": "not queued: exact floating-weight compatible implementation needed",
        "full_lifecycle_cost": "partial: historical label generation cost unavailable"})


if __name__ == "__main__":
    main()
