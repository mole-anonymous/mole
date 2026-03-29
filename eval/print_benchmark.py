import argparse
import json
import os
from typing import Optional, Tuple, Dict, Any, List

import numpy as np
import pandas as pd

def parse_args():
    parser = argparse.ArgumentParser(description="Print benchmark summary metrics from eval JSON output.")
    default_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_result.json")
    parser.add_argument("--json_path", default=default_json, help="Path to benchmark_result.json")
    default_baseline_json = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_result.json")
    parser.add_argument("--baseline_json_path", default=default_baseline_json, help="Path to baseline_result.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--key", default=None, help="Specific top-level key (defaults to last)")
    group.add_argument("--all", action="store_true", help="Print all top-level keys")
    parser.add_argument("--csv", default=None, help="Optional path to write aggregated table as CSV")
    return parser.parse_args()

# helper function
def mean_or_none(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=float)
    return float(arr.mean())

# mean of error into mHa
def compute_energy_error(test_model_energy_error: Optional[List[float]]) -> Optional[float]:
    if not test_model_energy_error:
        return None
    # convert units to mHa
    energy_err_mha = [float(e) * 1000 for e in test_model_energy_error]
    return mean_or_none(energy_err_mha)

# compute speedup from eval and baseline results
def compute_speedup(cc_speedup_eval: Optional[Dict[str, Any]], cc_speedup_baseline: Optional[Dict[str, Any]]) -> Optional[float]:
    """Compute CC/ML speedup.

    eval JSON stores ML timings via `ml_timing()` (ml_only_timings).
    baseline JSON stores CC timings via `cc_timing()` (cc_timings).
    """
    if not cc_speedup_eval or not cc_speedup_baseline:
        return None

    ml_only_timings = cc_speedup_eval.get("ml_only_timings") or []
    cc_timings = cc_speedup_baseline.get("cc_timings") or []
    if not ml_only_timings or not cc_timings:
        return None

    total_ml = float(np.sum(np.asarray(ml_only_timings, dtype=float)))
    total_cc = float(np.sum(np.asarray(cc_timings, dtype=float)))
    if total_ml <= 0:
        return None
    return total_cc / total_ml

# compute cycle reduction from eval or baseline results
def _avg_iters_from_ccr(ccr: Optional[Dict[str, Any]], which: str) -> Optional[float]:
    if not ccr:
        return None
    final = ccr.get("final_results", {}) or {}
    if which == "with_ml":
        if "avg_iters_with_ml_guess" in final:
            return float(final["avg_iters_with_ml_guess"])
        per_sample = ccr.get("per_sample", []) or []
        if per_sample:
            lens = [len((item.get("trace_with_ml_guess") or [])) for item in per_sample]
            lens = [x for x in lens if x > 0]
            return float(np.mean(lens)) if lens else None
        return None
    if which == "default":
        if "avg_iters_default_guess" in final:
            return float(final["avg_iters_default_guess"])
        per_sample = ccr.get("per_sample", []) or []
        if per_sample:
            lens = [len((item.get("trace_default_guess") or [])) for item in per_sample]
            lens = [x for x in lens if x > 0]
            return float(np.mean(lens)) if lens else None
        return None
    raise ValueError(f"Unknown which='{which}'")

# compute cycle reduction from eval and baseline results
def compute_cycle_reduction(cc_cycle_reduction_eval: Optional[Dict[str, Any]], cc_cycle_reduction_baseline: Optional[Dict[str, Any]]) -> Optional[float]:
    """Compute avg iteration reduction (default - ML).

    eval may come from `cc_cycle_reduction_ml()` (only ML trace) or `cc_cycle_reduction()` (both traces).
    baseline comes from `cc_cycle_reduction_default()` (default-only trace).
    """
    if not cc_cycle_reduction_eval:
        return None
    final_eval = (cc_cycle_reduction_eval.get("final_results", {}) or {})
    if "avg_iter_reduction" in final_eval:
        return float(final_eval["avg_iter_reduction"])

    avg_with_ml = _avg_iters_from_ccr(cc_cycle_reduction_eval, "with_ml")
    avg_default = _avg_iters_from_ccr(cc_cycle_reduction_baseline, "default")
    if avg_with_ml is None or avg_default is None:
        return None
    return float(avg_default - avg_with_ml)

# compute dipole magnitude error from eval results
def compute_dipole_mag_error(cc_dipole: Optional[Dict[str, Any]]) -> Optional[float]:
    dip = cc_dipole
    if not dip:
        return None
    # final = dip.get("final_results", {}) or {}
    # if "avg_mag_diff" in final:
    #     return float(final["avg_mag_diff"])
    ml_dipoles = dip.get("ml_dipoles", [])
    gt_dipoles = dip.get("gt_dipoles", [])
    mp2_dipoles = dip.get("mp2_dipoles", [])
    if not (ml_dipoles and gt_dipoles and mp2_dipoles):
        return None
    mag_diff = []
    mag_diff_mp2 = []
    for ml, gt, mp2 in zip(ml_dipoles, gt_dipoles, mp2_dipoles):
        ml = np.array(ml)
        gt = np.array(gt)
        mp2 = np.array(mp2)
        ml_diff_mag = np.linalg.norm(ml - gt)
        mp2_diff_mag = np.linalg.norm(mp2 - gt)
        mag_diff.append(ml_diff_mag)
        mag_diff_mp2.append(mp2_diff_mag)
    print(f"AVG DIPOLE MAG DIFF ML: {mean_or_none(mag_diff):.5g}")
    print(f"AVG DIPOLE MAG DIFF MP2: {mean_or_none(mag_diff_mp2):.5g}")
    mag_diff = dip.get("mag_diff", [])
    return mean_or_none(mag_diff)

# helper to collect row data for aggregated DataFrame
def collect_benchmark_row(
    eval_results: Dict[str, Any], 
    baseline_results: Dict[str, Any],
    root_key: str,
    ) -> Dict[str, Any]:

    # Collect row data for aggregated DataFrame
    meta = eval_results.get("metadata", {}) or {}
    model_run_name = meta.get("model_run_name")
    dataset = meta.get("dataset_path") or meta.get("dataset_inpath")
    dataset_short = os.path.basename(os.path.normpath(dataset)) if isinstance(dataset, str) else 'N/A'

    baseline_results = baseline_results or {}

    energy_err = compute_energy_error(eval_results.get("test_model_energy_error"))
    speedup = compute_speedup(
        eval_results.get("cc_speedup"),
        baseline_results.get("cc_speedup"),
    )
    cycle_red = compute_cycle_reduction(
        eval_results.get("cc_cycle_reduction"),
        baseline_results.get("cc_cycle_reduction"),
    )
    dipole_err = compute_dipole_mag_error(eval_results.get("cc_dipole"))
    return {
        "key": root_key,
        "dataset": dataset_short,
        "model": model_run_name,
        "mean_test_energy_err_mHa": energy_err,
        "timing_speedup": speedup,
        "avg_cycle_reduction": cycle_red,
        "avg_dipole_mag_err_D": dipole_err,
    }


# from eval_results.metadata, get dataset_inpath and match to baseline (based on dataset_inpath)
# then return the baseline result for that dataset, or None if not found
def find_baseline_for_dataset(
    baseline_data: Dict[str, Any], 
    eval_metadata: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:

    dataset_inpath = eval_metadata.get("dataset_inpath")
    # normalize paths for more robust matching (e.g. os.path.normpath, os.path.abspath, etc.)
    dataset_inpath = os.path.normpath(dataset_inpath) if dataset_inpath else None

    for key, result in baseline_data.items():
        meta = result.get("metadata", {}) or {}
        baseline_dataset = meta.get("dataset_inpath") or meta.get("dataset_path")
        baseline_dataset = os.path.normpath(baseline_dataset) if baseline_dataset else None
        if baseline_dataset == dataset_inpath:
            return result
    return None

def main():
    args = parse_args()
    if not os.path.isfile(args.json_path):
        raise FileNotFoundError(f"JSON file not found: {args.json_path}")
    with open(args.json_path, "r") as f:
        eval_data = json.load(f)
    if not isinstance(eval_data, dict) or len(eval_data) == 0:
        raise ValueError("Invalid or empty JSON structure")

    if not os.path.isfile(args.baseline_json_path):
        raise FileNotFoundError(f"Baseline JSON file not found: {args.baseline_json_path}")
    with open(args.baseline_json_path, "r") as f:
        baseline_data = json.load(f)

    keys: List[str] = list(eval_data.keys())
    # Decide which keys to process 
    if not args.all:
        if args.key:
            if args.key not in keys:
                raise KeyError(f"Key '{args.key}' not found. Available: {keys}")
            keys = [args.key]
        else:
            keys = [keys[-1]]  # default to last if nothing else specified

    print(f"Processing {len(keys)} key(s): {keys}")
    rows = []
    for root_key in keys:
        eval_results = eval_data[root_key]
        eval_metadata = eval_results.get("metadata", {})
        baseline_results = find_baseline_for_dataset(baseline_data, eval_metadata)

        if not isinstance(eval_results, dict):
            print(f"Skipping '{root_key}' (value not a dict)")
            continue

        # Collect row data for aggregated DataFrame
        rows.append(collect_benchmark_row(eval_results, baseline_results, root_key))

    if rows:
        df = pd.DataFrame(rows)
        # Order columns
        ordered_cols = [
            "key",
            "dataset",
            "model",
            "mean_test_energy_err_mHa",
            "timing_speedup",
            "avg_cycle_reduction",
            "avg_dipole_mag_err_D",
        ]
        df = df[ordered_cols]
        # Print nicely formatted table
        # first rename columns for display
        df_display = df.rename(columns={
            "key": "Key",
            "dataset": "Dataset",
            "model": "Model",
            "mean_test_energy_err_mHa": "Energy MAE (mHa)",
            "timing_speedup": "Timing Speedup (x)",
            "avg_cycle_reduction": "Avg Cycle Reduction (iters)",
            "avg_dipole_mag_err_D": "Avg Dipole Mag Error (D)",
        })
        
        print("\nAggregated Benchmark Table:")
        print(df_display.to_string(index=False, float_format=lambda x: f"{x:.5g}"))
        if args.csv:
            df_display.to_csv(args.csv, index=False)
            print(f"\nSaved CSV to: {args.csv}")
    else:
        print("No valid benchmark entries to aggregate.")

if __name__ == "__main__":
    main()
