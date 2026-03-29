import argparse
import json
import os
import traceback
from typing import Optional, Tuple, Dict, Any

import numpy as np
import matplotlib.pyplot as plt

def parse_args():
    parser = argparse.ArgumentParser(description="Plot benchmarks from eval JSON output.")
    default_json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_result.json")
    default_baseline_json_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "baseline_result.json")
    parser.add_argument("--json_path", default=default_json_path, help="Path to the eval JSON file produced by eval.py")
    parser.add_argument("--baseline_json_path", default=default_baseline_json_path, help="Path to baseline_result.json")
    parser.add_argument("--outdir", default=None, help="Directory to write plots (defaults to JSON's directory)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--key", default=None, help="Top-level result key in JSON (defaults to last key or all if --all)")
    group.add_argument("--all", action="store_true", help="Plot all available benchmark keys")
    parser.add_argument("--loglog_fit", default=True, action=argparse.BooleanOptionalAction, help="Enable log-log scaling fits in speedup plots")
    return parser.parse_args()

def plot_cc_cycle_reduction(cc_cycle_reduction: Dict[str, Any], outdir: str, tag: str) -> str:
    """Plot error vs iterations for ML-initialized vs default initialization.

    Saves a PNG and returns its path.
    """
    if cc_cycle_reduction is None:
        return ""
    per_sample = cc_cycle_reduction.get("per_sample", [])
    if len(per_sample) == 0:
        raise ValueError("cc_cycle_reduction.per_sample is empty; nothing to plot.")

    plt.figure(figsize=(10, 5))
    n_tot = len(per_sample)
    max_iter_with_ml_guess = max(len(item.get("trace_with_ml_guess", [])) for item in per_sample)
    max_iter_default_guess = max(len(item.get("trace_default_guess", [])) for item in per_sample)
    max_iter = max(max_iter_with_ml_guess, max_iter_default_guess)
    iters = np.arange(max_iter)
    
    # Per-iteration sums and counts (avoid treating missing iterations as zero error)
    with_ml_sum = np.zeros(max_iter)
    with_ml_count = np.zeros(max_iter, dtype=int)
    default_sum = np.zeros(max_iter)
    default_count = np.zeros(max_iter, dtype=int)

    for i, item in enumerate(per_sample):
        gt = float(item.get("ground_truth_e_corr", 0.0))
        with_ml_guess = np.asarray(item.get("trace_with_ml_guess", []), dtype=float)
        default_guess = np.asarray(item.get("trace_default_guess", []), dtype=float)

        with_ml_guess_error = np.abs(with_ml_guess - gt)
        for j, e in enumerate(with_ml_guess_error):
            with_ml_sum[j] += e
            with_ml_count[j] += 1
        default_guess_error = np.abs(default_guess - gt)
        for j, e in enumerate(default_guess_error):
            default_sum[j] += e
            default_count[j] += 1
    
        if with_ml_guess.size > 0:
            plt.plot(iters[:with_ml_guess.size], with_ml_guess_error, alpha=1/n_tot, color="blue", label=("ML-initialized (runs)" if i == 0 else None))
        if default_guess.size > 0:
            plt.plot(iters[:default_guess.size], default_guess_error, alpha=1/n_tot, color="red", label=("Default Initialization (runs)" if i == 0 else None))

    ml_avg = np.empty(max_iter)
    ml_avg.fill(np.nan)
    mask_ml = with_ml_count > 0
    ml_avg[mask_ml] = with_ml_sum[mask_ml] / with_ml_count[mask_ml]

    default_avg = np.empty(max_iter)
    default_avg.fill(np.nan)
    mask_default = default_count > 0
    default_avg[mask_default] = default_sum[mask_default] / default_count[mask_default]

    # let's get the average number of iters, and plot only up to that:
    average_iters_with_ml_guess = np.mean(np.array([len(item.get("trace_with_ml_guess", [])) for item in per_sample]))
    average_iters_default_guess = np.mean(np.array([len(item.get("trace_default_guess", [])) for item in per_sample]))

    print(f"Average iters with ML guess: {average_iters_with_ml_guess}")
    print(f"Average iters default guess: {average_iters_default_guess}")
    # turn into ints first:
    average_iters_with_ml_guess = int(average_iters_with_ml_guess)
    average_iters_default_guess = int(average_iters_default_guess)

    ml_avg = ml_avg[:average_iters_with_ml_guess]
    default_avg = default_avg[:average_iters_default_guess]
    mask_ml = mask_ml[:average_iters_with_ml_guess]
    mask_default = mask_default[:average_iters_default_guess]
    iters_ml = iters[:average_iters_with_ml_guess]
    iters_default = iters[:average_iters_default_guess]

    # Plot averages only over iterations that have data (avoid misleading zero line)
    plt.plot(iters_ml[mask_ml], ml_avg[mask_ml], color="blue", marker="o", linewidth=2, label="ML-initialized (Average)")
    plt.plot(iters_default[mask_default], default_avg[mask_default], color="red", marker="x", linewidth=2, label="Default Initialization (Average)")

    plt.yscale("log")
    max_iter_show = max(np.where(mask_ml)[0].max() if np.any(mask_ml) else 0, np.where(mask_default)[0].max() if np.any(mask_default) else 0)
    max_iter_show = max(7, max_iter_show)  # show at least 7 iterations
    # max_iter_show = 15
    # make sure x axis is integer ticks
    plt.xticks(iters)
    plt.xlim(0.0, max_iter_show + 0.5)
    plt.ylim(1e-6, 0.5)
    plt.xlabel("Iterations")
    plt.ylabel("Correlation Energy Error (a.u.)")
    plt.legend()
    plt.title("CCSD Iterations Comparison")

    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, f"cc_iter_{tag}.png")
    plt.savefig(outpath, bbox_inches="tight", dpi=300)
    plt.close()
    return outpath


def _fit_loglog(x: np.ndarray, y: np.ndarray, n_points: int) -> Optional[Tuple[float, float, np.ndarray, np.ndarray]]:
    """Fit y ~ a * x^b using last n_points in log-log space.
    Returns (slope b, intercept log(a), x_fit, y_fit) or None if insufficient data.
    """
    if x.size < 2 or y.size < 2:
        return None
    # use last n_points
    n = min(n_points, x.size)
    x_seg = x[-n:]
    y_seg = y[-n:]
    # filter positive for log
    mask = (x_seg > 0) & (y_seg > 0)
    x_seg = x_seg[mask]
    y_seg = y_seg[mask]
    if x_seg.size < 2:
        return None
    log_x = np.log(x_seg)
    log_y = np.log(y_seg)
    coeffs = np.polyfit(log_x, log_y, 1)
    b, log_a = coeffs[0], coeffs[1]
    x_fit = np.linspace(x_seg.min(), x_seg.max(), 50)
    y_fit = np.exp(b * np.log(x_fit) + log_a)
    return float(b), float(log_a), x_fit, y_fit


def plot_speedup(cc_speedup: Dict[str, Any], outdir: str, tag: str, loglog_fit: bool) -> str:
    """Plot ML vs CCSD timing comparison with optional scaling fits."""
    sizes = np.asarray(cc_speedup.get("nbasis_list", []), dtype=float)
    ml_only = np.asarray(cc_speedup.get("ml_only_timings", []), dtype=float)
    mp2 = np.asarray(cc_speedup.get("mp2_only_timings", []), dtype=float)
    cc = np.asarray(cc_speedup.get("cc_timings", []), dtype=float)

    # Prefer explicit ml_timings if present, else derive as ml_only + mp2 if possible
    ml_raw = cc_speedup.get("ml_timings")
    if ml_raw is not None and len(ml_raw) > 0:
        ml = np.asarray(ml_raw, dtype=float)
    elif ml_only.size > 0 and mp2.size > 0:
        n = min(ml_only.size, mp2.size)
        ml = ml_only[:n] + mp2[:n]
        ml_only = ml_only[:n]
        mp2 = mp2[:n]
    else:
        ml = np.asarray([], dtype=float)

    if sizes.size == 0 or cc.size == 0 or (ml.size == 0 and ml_only.size == 0):
        raise ValueError("Timing arrays are empty; cannot plot speedup.")

    # Truncate all arrays to common length (robust to slight mismatches)
    lengths = [sizes.size, cc.size]
    if ml.size > 0:
        lengths.append(ml.size)
    if ml_only.size > 0:
        lengths.append(ml_only.size)
    if mp2.size > 0:
        lengths.append(mp2.size)
    n_common = int(min(lengths))
    sizes = sizes[:n_common]
    cc = cc[:n_common]
    if ml.size > 0:
        ml = ml[:n_common]
    if ml_only.size > 0:
        ml_only = ml_only[:n_common]
    if mp2.size > 0:
        mp2 = mp2[:n_common]

    # Ensure sorted by size
    order = np.argsort(sizes)
    sizes = sizes[order]
    ml_only = ml_only[order]
    mp2 = mp2[order]
    cc = cc[order]
    if ml.size > 0:
        ml = ml[order]
    
    # Filter out missing CC timings (keep arrays aligned)
    mask = cc > 0
    sizes = sizes[mask]
    cc = cc[mask]
    if ml.size > 0:
        ml = ml[mask]
    if ml_only.size > 0:
        ml_only = ml_only[mask]
    if mp2.size > 0:
        mp2 = mp2[mask]


    plt.figure(figsize=(10, 5))

    fit_ml, fit_ml_only, fit_mp2, fit_cc = None, None, None, None
    if loglog_fit:
        # Fit last up to 5 points in log-log space
        n_points = min(6, sizes.size)
        fit_ml = _fit_loglog(sizes, ml, n_points) if ml.size > 0 else None
        fit_ml_only = _fit_loglog(sizes, ml_only, n_points)
        fit_mp2 = _fit_loglog(sizes, mp2, n_points)
        fit_cc = _fit_loglog(sizes, cc, n_points)

        # Plot fits if available
        for fit, color in ((fit_ml, "gray"), (fit_ml_only, "gray"), (fit_mp2, "gray"), (fit_cc, "gray")):
            if fit is not None:
                _, _, x_fit, y_fit = fit
                plt.plot(x_fit, y_fit, linestyle="--", color=color, alpha=0.5)

    # Labels with exponents if available
    def _label(base: str, fit: Optional[Tuple[float, float, np.ndarray, np.ndarray]]):
        return f"{base} $O(n^{{{fit[0]:.1f}}})$" if fit is not None else base

    if ml.size > 0:
        plt.plot(sizes, ml, marker="o", linestyle="-", color="blue", label=_label("ML Time (includes MP2)", fit_ml))
    plt.plot(sizes, ml_only, marker="o", linestyle="-", color="blue", alpha=0.5, label=_label("ML Time (excludes MP2)", fit_ml_only))
    plt.plot(sizes, mp2, marker="o", linestyle="-", color="teal", alpha=0.3, label=_label("MP2 Time", fit_mp2))
    plt.plot(sizes, cc, marker="x", linestyle="-", color="red", label=_label("CCSD Time", fit_cc))

    plt.yscale("log")
    plt.xscale("log")
    plt.xlabel("Number of basis functions")
    plt.ylabel("Time (s)")
    plt.title("ML Prediction vs CCSD Time Comparison")
    plt.legend()
    plt.grid(True, which="both", ls=":", alpha=0.4)

    os.makedirs(outdir, exist_ok=True)
    outpath = os.path.join(outdir, f"ml_vs_cc_time_{tag}.png")
    plt.savefig(outpath, bbox_inches="tight", dpi=300)
    print(f"Saved plot to {outpath}")
    plt.close()
    return outpath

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

def merge_cc_cycle_reduction(
    cc_cycle_reduction_eval: Optional[Dict[str, Any]],
    cc_cycle_reduction_baseline: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Merge eval (ML trace) with baseline (default trace + ground truth)."""
    if not cc_cycle_reduction_eval:
        return None
    if not cc_cycle_reduction_baseline:
        return cc_cycle_reduction_eval

    # If eval already contains default trace and ground truth, keep it.
    eval_ps = cc_cycle_reduction_eval.get("per_sample") or []
    if eval_ps and ("trace_default_guess" in (eval_ps[0] or {}) and "ground_truth_e_corr" in (eval_ps[0] or {})):
        return cc_cycle_reduction_eval

    base_ps = cc_cycle_reduction_baseline.get("per_sample") or []
    if not eval_ps or not base_ps:
        return cc_cycle_reduction_eval

    n = min(len(eval_ps), len(base_ps))
    merged_ps = []
    for i in range(n):
        merged_item: Dict[str, Any] = {}
        merged_item.update(base_ps[i] or {})
        merged_item.update(eval_ps[i] or {})
        merged_ps.append(merged_item)

    final_results: Dict[str, Any] = {}
    final_results.update(cc_cycle_reduction_baseline.get("final_results", {}) or {})
    final_results.update(cc_cycle_reduction_eval.get("final_results", {}) or {})

    return {
        "per_sample": merged_ps,
        "final_results": final_results,
    }


def merge_cc_speedup(
    cc_speedup_eval: Optional[Dict[str, Any]],
    cc_speedup_baseline: Optional[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Merge eval ML timings with baseline CC/MP2 timings."""
    if not cc_speedup_eval:
        return None
    if not cc_speedup_baseline:
        return cc_speedup_eval

    nbasis_list = cc_speedup_baseline.get("nbasis_list") or cc_speedup_eval.get("nbasis_list") or []
    ml_only = cc_speedup_eval.get("ml_only_timings") or []
    mp2 = cc_speedup_baseline.get("mp2_only_timings") or []
    cc = cc_speedup_baseline.get("cc_timings") or []

    # Derive total ML timing as ml_only + mp2 when possible
    ml_total = []
    if ml_only and mp2:
        n = min(len(ml_only), len(mp2))
        ml_total = [float(ml_only[i]) + float(mp2[i]) for i in range(n)]

    return {
        "nbasis_list": nbasis_list,
        "ml_only_timings": ml_only,
        "mp2_only_timings": mp2,
        "cc_timings": cc,
        "ml_timings": ml_total,
    }

def main():
    args = parse_args()
    if not os.path.isfile(args.json_path):
        raise FileNotFoundError(f"JSON file not found: {args.json_path}")
    with open(args.json_path, "r") as f:
        data = json.load(f)
    if not isinstance(data, dict) or len(data) == 0:
        raise ValueError("Invalid or empty JSON structure")

    if not os.path.isfile(args.baseline_json_path):
        raise FileNotFoundError(f"Baseline JSON file not found: {args.baseline_json_path}")
    with open(args.baseline_json_path, "r") as f:
        baseline_data = json.load(f)
    if not isinstance(baseline_data, dict) or len(baseline_data) == 0:
        raise ValueError("Invalid or empty baseline JSON structure")

    keys = list(data.keys())
    # Decide which keys to process
    if not args.all:
        if args.key:
            if args.key not in keys:
                raise KeyError(f"Key '{args.key}' not found. Available: {keys}")
            keys = [args.key]
        else:
            keys = [keys[-1]]  # default to last

    outdir = args.outdir or os.path.join(os.path.dirname(os.path.abspath(args.json_path)), "plots")
    os.makedirs(outdir, exist_ok=True)

    print(f"Processing {len(keys)} key(s): {keys}")
    for root_key in keys:
        results = data[root_key]
        if not isinstance(results, dict):
            print(f"Skipping '{root_key}' (value not a dict)")
            continue

        metadata = results.get("metadata", {}) or {}
        model_run_name = metadata.get("model_run_name", None)
        dataset_inpath = metadata.get("dataset_inpath", None)
        dataset_name = os.path.basename(dataset_inpath.rstrip("/")) if dataset_inpath else "unknown_dataset"
        tag = f"{dataset_name}_{model_run_name}" if model_run_name else dataset_name

        baseline_results = find_baseline_for_dataset(baseline_data, metadata) if baseline_data else None

        print(f"Key: {root_key} -> tag '{tag}'")
        if "cc_cycle_reduction" in results:
            try:
                ccr_merged = merge_cc_cycle_reduction(
                    results.get("cc_cycle_reduction"),
                    (baseline_results or {}).get("cc_cycle_reduction"),
                )
                ccr_path = plot_cc_cycle_reduction(ccr_merged, outdir, tag)
                print(f"  Saved: {ccr_path}")
            except Exception as e:
                print(f"  cc_cycle_reduction plot failed: {e}")
                # show error line:
                traceback.print_exc()
        if "cc_speedup" in results:
            try:
                speedup_merged = merge_cc_speedup(
                    results.get("cc_speedup"),
                    (baseline_results or {}).get("cc_speedup"),
                )
                sp_path = plot_speedup(speedup_merged, outdir, tag, args.loglog_fit)
                print(f"  Saved: {sp_path}")
            except Exception as e:
                print(f"  cc_speedup plot failed: {e}")
                # show error line:
                traceback.print_exc()


if __name__ == "__main__":
    main()

