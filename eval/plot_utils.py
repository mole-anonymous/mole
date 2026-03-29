import os
import numpy as np
import pandas as pd
import json
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.pyplot as plt


def cc_from_mace(results_path: str, data_label: str):
    """Placeholder for CCSD from MACE model for comparison."""
    # load csv results
    df = pd.read_csv(results_path)
    df = df[df["dataset"] == data_label]
    df.rename(
        columns={
            "ref_energy": "e_corr_groundtruth",
            "mace_energy": "e_corr_mace",
            "molecule_index": "folder_idx",
        },
        inplace=True,
    )
    mace_results = {col: df[col].tolist() for col in df.columns}
    return mace_results


def cc_comparison_from_json(json_path: str, key: str) -> dict:
    """Load CCSD comparison results from JSON file."""
    if not os.path.isfile(json_path):
        raise FileNotFoundError(f"JSON file not found: {json_path}")
    with open(json_path, "r") as f:
        data = json.load(f)
    if not isinstance(data, dict) or len(data) == 0:
        raise ValueError("Invalid or empty JSON structure")

    keys = list(data.keys())
    # Decide which keys to process
    if key:
        if key not in keys:
            raise KeyError(f"Key '{key}' not found. Available: {keys}")
        results = data[key]
    else:
        print("Key not specified; defaulting to last key in JSON.")
        results = data[keys[-1]]  # default to last
    if "energy_evaluations" not in results.keys():
        raise KeyError("Missing 'energy_evaluations' in JSON results")

    energy_evaluations: dict = results["energy_evaluations"]
    dataset_dirnames: dict = results["metadata"]["dataset_dirnames"]
    folder_idxs = [
        int(folder_name.split("_")[-1]) for folder_name in dataset_dirnames.values()
    ]
    ordering = np.argsort(folder_idxs)
    energy_evaluations_ordered = {
        key: [energy_evaluations[key][idx] for idx in ordering]
        for key in energy_evaluations.keys()
    }

    # now for tag:
    metadata = results.get("metadata", {})
    model_run_name = metadata.get("model_run_name", None)
    dataset_inpath = metadata.get("dataset_inpath", None)
    dataset_name = (
        os.path.basename(dataset_inpath.rstrip("/"))
        if dataset_inpath
        else "unknown_dataset"
    )
    tag = f"{dataset_name}_{model_run_name}" if model_run_name else dataset_name

    return energy_evaluations_ordered, tag, dataset_name


def process_comparison_results(
    cc_comparison_results: dict,
    mace_results: dict,
    mace_results_nomp2: dict | None = None,
    bond_length_values: list[float] = [],
    starting_idx: int = 0,
    ending_idx: int = -1,
    shift_to_minimum: bool = False,
) -> dict:

    e_hf = cc_comparison_results["e_hf"]
    e_uhf = cc_comparison_results["e_uhf"]
    ssquared = cc_comparison_results["ssquared"]
    e_corr_mp2 = cc_comparison_results["e_corr_mp2"]
    e_corr_groundtruth = cc_comparison_results["e_corr_groundtruth"]
    e_corr_ml_guess = cc_comparison_results["e_corr_ml_guess"]
    e_corr_mace = mace_results["e_corr_mace"]
    e_corr_groundtruth_mace = mace_results["e_corr_groundtruth"]
    if mace_results_nomp2 is not None:
        e_corr_groundtruth_mace_nomp2 = mace_results_nomp2["e_corr_groundtruth"]
        e_corr_mace_nomp2 = mace_results_nomp2["e_corr_mace"]

    # truncate points to a smaller length:
    bond_length_values = bond_length_values[starting_idx:ending_idx]
    e_hf = e_hf[starting_idx:ending_idx]
    e_uhf = e_uhf[starting_idx:ending_idx]
    ssquared = ssquared[starting_idx:ending_idx]
    e_corr_mp2 = e_corr_mp2[starting_idx:ending_idx]
    e_corr_groundtruth = e_corr_groundtruth[starting_idx:ending_idx]
    e_corr_ml_guess = e_corr_ml_guess[starting_idx:ending_idx]
    e_corr_mace = e_corr_mace[starting_idx:ending_idx]
    e_corr_groundtruth_mace = e_corr_groundtruth_mace[starting_idx:ending_idx]
    if mace_results_nomp2 is not None:
        e_corr_mace_nomp2 = e_corr_mace_nomp2[starting_idx:ending_idx]
        e_corr_groundtruth_mace_nomp2 = e_corr_groundtruth_mace_nomp2[
            starting_idx:ending_idx
        ]

    total_energy_hf = np.array(e_hf)
    total_energy_uhf = np.array(e_uhf)
    ssquared = np.array(ssquared)
    total_energy_mp2 = np.array(e_hf) + np.array(e_corr_mp2)
    total_energy_groundtruth = np.array(e_hf) + np.array(e_corr_groundtruth)
    total_energy_ml_guess = np.array(e_hf) + np.array(e_corr_ml_guess)
    total_energy_mace = np.array(total_energy_mp2) + np.array(e_corr_mace)
    total_energy_groundtruth_mace = np.array(total_energy_mp2) + np.array(
        e_corr_groundtruth_mace
    )
    if mace_results_nomp2 is not None:
        total_energy_mace_nomp2 = np.array(e_corr_mace_nomp2)
        total_energy_groundtruth_mace_nomp2 = np.array(e_corr_groundtruth_mace_nomp2)

    # find first index where <S^2> exceeds threshold, aka Coulson-Fischer point
    cf_point = None
    ssquared_mask = ssquared > 1e-3
    if np.any(ssquared_mask):
        cf_point = int(np.argmax(ssquared_mask))
        print(
            f"Contamination found at index {cf_point}, bond length {bond_length_values[cf_point]:.4f} Å, <S^2> = {ssquared[cf_point]:.6f}"
        )
    else:
        print("No <S^2> value exceeds 1e-3")

    # check ground truths match:
    # assert np.allclose(total_energy_groundtruth, total_energy_groundtruth_mace, atol=1e-3), "Ground truth CCSD energies from two sources do not match!"
    # print them instead:
    # for i in range(len(total_energy_groundtruth)):
    #     diff = total_energy_groundtruth[i] - total_energy_groundtruth_mace[i]
    #     print(f"Sample {i}: Ground truth CCSD energy difference between sources: {diff:.8f} Hartree")

    if shift_to_minimum:
        # Shift energies to relative scale for better visualization
        total_energy_hf = (
            total_energy_hf - np.min(total_energy_hf)
        ) * 1000.0  # to mHartree
        total_energy_uhf = (
            total_energy_uhf - np.min(total_energy_uhf)
        ) * 1000.0  # to mHartree
        total_energy_mp2 = (
            total_energy_mp2 - np.min(total_energy_mp2)
        ) * 1000.0  # to mHartree
        total_energy_ml_guess = (
            total_energy_ml_guess - np.min(total_energy_ml_guess)
        ) * 1000.0  # to mHartree
        total_energy_groundtruth = (
            total_energy_groundtruth - np.min(total_energy_groundtruth)
        ) * 1000.0  # to mHartree
        total_energy_mace = (
            total_energy_mace - np.min(total_energy_mace)
        ) * 1000.0  # to mHartree
        if mace_results_nomp2 is not None:
            total_energy_mace_nomp2 = (
                total_energy_mace_nomp2 - np.min(total_energy_mace_nomp2)
            ) * 1000.0  # to mHartree
            total_energy_groundtruth_mace_nomp2 = (
                total_energy_groundtruth_mace_nomp2
                - np.min(total_energy_groundtruth_mace_nomp2)
            ) * 1000.0  # to mHartree

        ml_energy_error = total_energy_ml_guess - total_energy_groundtruth
        mace_energy_error = total_energy_mace - total_energy_groundtruth
        if mace_results_nomp2 is not None:
            mace_nomp2_energy_error = (
                total_energy_mace_nomp2 - total_energy_groundtruth_mace_nomp2
            )
    else:
        ml_energy_error = (
            total_energy_ml_guess - total_energy_groundtruth
        ) * 1000.0  # to mHartree
        mace_energy_error = (
            total_energy_mace - total_energy_groundtruth
        ) * 1000.0  # to mHartree
        if mace_results_nomp2 is not None:
            mace_nomp2_energy_error = (
                total_energy_mace_nomp2 - total_energy_groundtruth_mace_nomp2
            ) * 1000.0  # to mHartree

    # print MAE errors:
    mae_ml = np.mean(np.abs(ml_energy_error))
    mae_mace = np.mean(np.abs(mace_energy_error))
    print(f"MAE of MoLe CCSD Guess: {mae_ml:.4f} mHartree")
    print(f"MAE of MACE CCSD: {mae_mace:.4f} mHartree")
    if mace_results_nomp2 is not None:
        mae_mace_nomp2 = np.mean(np.abs(mace_nomp2_energy_error))
        print(f"MAE of MACE (no MP2): {mae_mace_nomp2:.4f} mHartree")
    return {
        "e_hf": total_energy_hf,
        "e_uhf": total_energy_uhf,
        "ssquared": ssquared.tolist(),
        "cf_point": cf_point,
        "e_corr_mp2": total_energy_mp2,
        "e_corr_groundtruth": total_energy_groundtruth,
        "e_corr_ml_guess": total_energy_ml_guess,
        "e_corr_mace": total_energy_mace,
        "e_corr_mace_nomp2": total_energy_mace_nomp2
        if mace_results_nomp2 is not None
        else None,
        "e_corr_groundtruth_mace": total_energy_groundtruth_mace,
        "e_corr_groundtruth_mace_nomp2": total_energy_groundtruth_mace_nomp2
        if mace_results_nomp2 is not None
        else None,
        "ml_energy_error": ml_energy_error,
        "mace_energy_error": mace_energy_error,
        "mace_nomp2_energy_error": mace_nomp2_energy_error
        if mace_results_nomp2 is not None
        else None,
        "bond_length_values": bond_length_values,
    }


def plot_energies_stretching(
    processed_results: dict,
    outpath: str,
    plt_title: str = "Energy Comparison for Bond Stretching",
    xlabel: str = "Bond Length (Å)",
    ylabel: str = "Total Energy (Hartree)",
    ylabel_inset: str = "Energy Error (mHartree)",
    plot_inset: bool = True,
    show_mp2: bool = True,
    figsize: tuple = (10, 6),
):
    bond_length_values = processed_results["bond_length_values"]
    # total_energy_hf = processed_results["e_hf"]
    # total_energy_uhf = processed_results["e_uhf"]
    total_energy_mp2 = processed_results["e_corr_mp2"]
    total_energy_ml_guess = processed_results["e_corr_ml_guess"]
    total_energy_groundtruth = processed_results["e_corr_groundtruth"]
    total_energy_mace = processed_results["e_corr_mace"]
    total_energy_mace_nomp2 = processed_results["e_corr_mace_nomp2"]
    cf_point = processed_results["cf_point"]
    ml_energy_error = processed_results["ml_energy_error"]
    mace_energy_error = processed_results["mace_energy_error"]
    mace_nomp2_energy_error = processed_results["mace_nomp2_energy_error"]

    fig, ax1 = plt.subplots(figsize=figsize)
    linewidth = 2.0
    if figsize[0] <= 6:
        linewidth = linewidth * float(figsize[0] / 10)
    marker_size = 8
    if figsize[0] <= 6:
        marker_size = marker_size * float(figsize[0] / 10)
    title_size = 20
    if figsize[0] <= 6:
        title_size = title_size * float(figsize[0] / 10)

    # ax1.plot(bond_length_values, total_energy_hf, label='HF', marker='^')
    # ax1.plot(bond_length_values, total_energy_uhf, label='UHF', marker='v')
    if show_mp2:
        ax1.plot(
            bond_length_values,
            total_energy_mp2,
            label="MP2",
            marker="x",
            linewidth=linewidth,
            markersize=marker_size,
            alpha=0.7,
        )
    ax1.plot(
        bond_length_values,
        total_energy_ml_guess,
        label="MoLe",
        color="tab:cyan",
        marker="s",
        linewidth=linewidth,
        markersize=marker_size,
        alpha=0.7,
    )
    ax1.plot(
        bond_length_values,
        total_energy_mace,
        label="MP2 + MACE ($\Delta$-MP2)",
        color="tab:orange",
        marker="d",
        linewidth=linewidth,
        markersize=marker_size,
        alpha=0.7,
    )
    if total_energy_mace_nomp2 is not None:
        ax1.plot(
            bond_length_values,
            total_energy_mace_nomp2,
            label="MACE",
            marker="o",
            color="tab:green",
            linewidth=linewidth,
            markersize=marker_size,
            alpha=0.7,
        )
    ax1.plot(
        bond_length_values,
        total_energy_groundtruth,
        label="CCSD (Ground Truth)",
        marker="o",
        color="k",
        linewidth=linewidth,
        markersize=marker_size,
        alpha=0.7,
    )
    if cf_point is not None:
        ax1.axvline(
            x=bond_length_values[cf_point],
            color="red",
            linestyle="--",
            label="Coulson-Fischer Point",
        )

    if plt_title is not None:
        ax1.set_title(plt_title, fontweight="bold", fontsize=title_size)

    # change xlimits to the range of bond lengths
    ax1.set_xlim(min(bond_length_values), max(bond_length_values))
    ax1.set_ylabel(ylabel, fontweight="bold", fontsize=12)
    ax1.tick_params(axis="both", which="major", labelsize=10)
    ax1.grid(True)
    ax1.set_xlim(min(bond_length_values), max(bond_length_values))
    ax1.set_xlabel(xlabel, fontweight="bold", fontsize=12)

    if plot_inset:
        inset_ratio = 0.45
        linewidth_inset = linewidth * inset_ratio
        marker_size_inset = marker_size * inset_ratio
        ax_inset = inset_axes(
            ax1,
            width=f"{inset_ratio * 100}%",
            height=f"{inset_ratio * 100}%",
            loc="upper right",
            borderpad=1.5,
        )
        ax_inset.plot(
            bond_length_values,
            ml_energy_error,
            label="MoLe",
            color="tab:cyan",
            marker="d",
            linestyle="--",
            linewidth=linewidth_inset,
            markersize=marker_size_inset,
        )
        ax_inset.plot(
            bond_length_values,
            mace_energy_error,
            label="MP2 + MACE ($\Delta$-MP2)",
            color="tab:orange",
            marker="d",
            linestyle="--",
            linewidth=linewidth_inset,
            markersize=marker_size_inset,
        )
        if mace_nomp2_energy_error is not None:
            ax_inset.plot(
                bond_length_values,
                mace_nomp2_energy_error,
                label="MACE",
                color="tab:green",
                marker="d",
                linestyle="--",
                linewidth=linewidth_inset,
                markersize=marker_size_inset,
            )

        ax_inset.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
        if cf_point is not None:
            ax_inset.axvline(
                x=bond_length_values[cf_point],
                color="red",
                linestyle="--",
                label="Coulson-Fischer Point",
            )
        ax_inset.set_ylabel(ylabel_inset, fontsize=8)
        ax_inset.tick_params(axis="both", which="major", labelsize=7)
        ax_inset.grid(True)
        # ax_inset.legend(fontsize=6)
        ax_inset.set_xlim(min(bond_length_values), max(bond_length_values))

        ax1.legend(loc="upper left", fontsize=10)
    else:
        ax1.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(outpath, bbox_inches="tight", dpi=300)
    plt.close()


def plot_energy_error_stretching(
    processed_results: dict,
    outpath: str,
    plt_title: str = "Energy Comparison for Bond Stretching",
    xlabel: str = "Bond Length (Å)",
    ylabel: str = "Energy Error (mHartree)",
    ylabel_inset: str = "Total Energy (Hartree)",
    plot_inset: bool = True,
    show_mp2: bool = True,
    figsize: tuple = (10, 6),
):
    bond_length_values = processed_results["bond_length_values"]
    # total_energy_hf = processed_results["e_hf"]
    # total_energy_uhf = processed_results["e_uhf"]
    total_energy_mp2 = processed_results["e_corr_mp2"]
    total_energy_ml_guess = processed_results["e_corr_ml_guess"]
    total_energy_groundtruth = processed_results["e_corr_groundtruth"]
    total_energy_mace = processed_results["e_corr_mace"]
    total_energy_mace_nomp2 = processed_results["e_corr_mace_nomp2"]
    cf_point = processed_results["cf_point"]
    ml_energy_error = processed_results["ml_energy_error"]
    mace_energy_error = processed_results["mace_energy_error"]
    mace_nomp2_energy_error = processed_results["mace_nomp2_energy_error"]

    fig, ax1 = plt.subplots(figsize=figsize)
    linewidth = 2.0
    if figsize[0] <= 6:
        linewidth = linewidth * float(figsize[0] / 10)
    marker_size = 8
    if figsize[0] <= 6:
        marker_size = marker_size * float(figsize[0] / 10)
    title_size = 20
    if figsize[0] <= 6:
        title_size = title_size * float(figsize[0] / 10)

    ax1.plot(
        bond_length_values,
        ml_energy_error,
        label="MoLe Energy Error",
        color="tab:cyan",
        marker="d",
        linestyle="--",
        linewidth=linewidth,
        markersize=marker_size,
    )
    ax1.plot(
        bond_length_values,
        mace_energy_error,
        label="MP2 + MACE",
        color="tab:orange",
        marker="d",
        linestyle="--",
        linewidth=linewidth,
        markersize=marker_size,
    )
    if mace_nomp2_energy_error is not None:
        ax1.plot(
            bond_length_values,
            mace_nomp2_energy_error,
            label="MACE",
            color="tab:green",
            marker="d",
            linestyle="--",
            linewidth=linewidth,
            markersize=marker_size,
        )
    ax1.axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    if cf_point is not None:
        ax1.axvline(
            x=bond_length_values[cf_point],
            color="red",
            linestyle="--",
            label="Coulson-Fischer Point",
        )

    if plt_title is not None:
        ax1.set_title(plt_title, fontweight="bold", fontsize=title_size)
    ax1.set_xlabel(xlabel, fontweight="bold", fontsize=12)
    ax1.set_ylabel(ylabel, fontweight="bold", fontsize=12)
    ax1.tick_params(axis="both", which="major", labelsize=10)
    ax1.set_xlim(min(bond_length_values), max(bond_length_values))
    ax1.grid(True)

    if plot_inset:
        inset_ratio = 0.45
        linewidth_inset = linewidth * inset_ratio
        marker_size_inset = marker_size * inset_ratio
        # inset axes for ML error
        ax_inset = inset_axes(
            ax1,
            width=f"{inset_ratio * 100}%",
            height=f"{inset_ratio * 100}%",
            loc="upper right",
            borderpad=1.5,
        )
        # ax_inset = ax1.inset_axes([0, 0, 1, 1], width=f"{inset_ratio*100}%", height=f"{inset_ratio*100}%", loc='best', borderpad=1.0)

        # ax1.plot(bond_length_values, total_energy_hf, label='HF', marker='^', linewidth=linewidth_inset, markersize=marker_size_inset)
        # ax1.plot(bond_length_values, total_energy_uhf, label='UHF', marker='v', linewidth=linewidth_inset, markersize=marker_size_inset)
        if show_mp2:
            ax_inset.plot(
                bond_length_values,
                total_energy_mp2,
                label="MP2",
                marker="x",
                linewidth=linewidth_inset,
                markersize=marker_size_inset,
                alpha=0.7,
            )
        ax_inset.plot(
            bond_length_values,
            total_energy_ml_guess,
            label="MoLe",
            color="tab:cyan",
            marker="s",
            linewidth=linewidth_inset,
            markersize=marker_size_inset,
            alpha=0.7,
        )
        ax_inset.plot(
            bond_length_values,
            total_energy_mace,
            label="MP2 + MACE ($\Delta$-MP2)",
            color="tab:orange",
            marker="d",
            linewidth=linewidth_inset,
            markersize=marker_size_inset,
            alpha=0.7,
        )
        if total_energy_mace_nomp2 is not None:
            ax_inset.plot(
                bond_length_values,
                total_energy_mace_nomp2,
                label="MACE",
                marker="o",
                color="tab:green",
                linewidth=linewidth_inset,
                markersize=marker_size_inset,
                alpha=0.7,
            )
        ax_inset.plot(
            bond_length_values,
            total_energy_groundtruth,
            label="CCSD (Ground Truth)",
            marker="o",
            color="k",
            linewidth=linewidth_inset,
            markersize=marker_size_inset,
            alpha=0.7,
        )
        if cf_point is not None:
            ax_inset.axvline(
                x=bond_length_values[cf_point],
                color="red",
                linestyle="--",
                label="Coulson-Fischer Point",
            )

        # change xlimits to the range of bond lengths
        ax_inset.set_xlim(min(bond_length_values), max(bond_length_values))
        ax_inset.set_ylabel(ylabel_inset, fontsize=8)
        ax_inset.tick_params(axis="both", which="major", labelsize=7)
        # ax_inset.legend(fontsize=6)
        ax_inset.grid(True)

        ax1.legend(loc="upper left", fontsize=10)
    else:
        ax1.legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(outpath, bbox_inches="tight", dpi=300)
    plt.close()


def plot_energy_and_error_stretching(
    processed_results: dict,
    outpath: str,
    plt_title: str = "Energy Comparison for Bond Stretching",
    xlabel: str = "Bond Length (Å)",
    ylabel: str = "Total Energy (Hartree)",
    ylabel_error: str = "Energy Error (mHartree)",
    show_mp2: bool = True,
    figsize: tuple = (10, 6),
):
    figsize = (figsize[0], figsize[1] * 2)  # make it taller for two subplots
    bond_length_values = processed_results["bond_length_values"]
    # total_energy_hf = processed_results["e_hf"]
    # total_energy_uhf = processed_results["e_uhf"]
    total_energy_mp2 = processed_results["e_corr_mp2"]
    total_energy_ml_guess = processed_results["e_corr_ml_guess"]
    total_energy_groundtruth = processed_results["e_corr_groundtruth"]
    total_energy_mace = processed_results["e_corr_mace"]
    total_energy_mace_nomp2 = processed_results["e_corr_mace_nomp2"]
    cf_point = processed_results["cf_point"]
    ml_energy_error = processed_results["ml_energy_error"]
    mace_energy_error = processed_results["mace_energy_error"]
    mace_nomp2_energy_error = processed_results["mace_nomp2_energy_error"]

    fig, axs = plt.subplots(nrows=2, ncols=1, figsize=figsize)
    linewidth = 2.0
    if figsize[0] <= 6:
        linewidth = linewidth * float(figsize[0] / 10)
    # adjust marker size
    marker_size = 8
    if figsize[0] <= 6:
        marker_size = marker_size * float(figsize[0] / 10)
    title_size = 20
    if figsize[0] <= 6:
        title_size = title_size * float(figsize[0] / 10)
    # top:

    # axs[0].plot(bond_length_values, total_energy_hf, label='HF', marker='^', linewidth=linewidth, markersize=marker_size, alpha=0.7)
    # axs[0].plot(bond_length_values, total_energy_uhf, label='UHF', marker='v', linewidth=linewidth, markersize=marker_size, alpha=0.7)
    if show_mp2:
        axs[0].plot(
            bond_length_values,
            total_energy_mp2,
            label="MP2",
            marker="x",
            linewidth=linewidth,
            markersize=marker_size,
            alpha=0.7,
        )
    axs[0].plot(
        bond_length_values,
        total_energy_ml_guess,
        label="MoLe",
        color="tab:cyan",
        marker="s",
        linewidth=linewidth,
        markersize=marker_size,
        alpha=0.7,
    )
    axs[0].plot(
        bond_length_values,
        total_energy_mace,
        label="MP2 + MACE ($\Delta$-MP2)",
        color="tab:orange",
        marker="d",
        linewidth=linewidth,
        markersize=marker_size,
        alpha=0.7,
    )
    if total_energy_mace_nomp2 is not None:
        axs[0].plot(
            bond_length_values,
            total_energy_mace_nomp2,
            label="MACE",
            marker="o",
            color="tab:green",
            linewidth=linewidth,
            markersize=marker_size,
            alpha=0.7,
        )
    axs[0].plot(
        bond_length_values,
        total_energy_groundtruth,
        label="CCSD (Ground Truth)",
        marker="o",
        color="k",
        linewidth=linewidth,
        markersize=marker_size,
        alpha=0.7,
    )
    if cf_point is not None:
        axs[0].axvline(
            x=bond_length_values[cf_point],
            color="red",
            linestyle="--",
            label="Coulson-Fischer Point",
        )

    if plt_title is not None:
        axs[0].set_title(plt_title, fontweight="bold", fontsize=title_size)

    # change xlimits to the range of bond lengths
    axs[0].set_xlim(min(bond_length_values), max(bond_length_values))
    axs[0].set_ylabel(ylabel, fontweight="bold", fontsize=12)
    axs[0].tick_params(axis="both", which="major", labelsize=10)
    axs[0].grid(True)
    axs[0].legend(fontsize=10)

    # bottom:
    axs[1].plot(
        bond_length_values,
        ml_energy_error,
        label="MoLe Energy Error",
        color="tab:cyan",
        marker="d",
        linestyle="--",
        linewidth=linewidth,
        markersize=marker_size,
    )
    axs[1].plot(
        bond_length_values,
        mace_energy_error,
        label="MP2 + MACE Energy Error",
        color="tab:orange",
        marker="d",
        linestyle="--",
        linewidth=linewidth,
        markersize=marker_size,
    )
    if mace_nomp2_energy_error is not None:
        axs[1].plot(
            bond_length_values,
            mace_nomp2_energy_error,
            label="MACE Energy Error",
            color="tab:green",
            marker="d",
            linestyle="--",
            linewidth=linewidth,
            markersize=marker_size,
        )
    axs[1].axhline(0.0, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)
    if cf_point is not None:
        axs[1].axvline(
            x=bond_length_values[cf_point],
            color="red",
            linestyle="--",
            label="Coulson-Fischer Point",
        )

    axs[1].set_xlabel(xlabel, fontweight="bold", fontsize=12)
    axs[1].set_ylabel(ylabel_error, fontweight="bold", fontsize=12)
    axs[1].tick_params(axis="both", which="major", labelsize=10)
    axs[1].set_xlim(min(bond_length_values), max(bond_length_values))
    axs[1].grid(True)
    # axs[1].legend(fontsize=10)

    plt.tight_layout()
    plt.savefig(outpath, bbox_inches="tight", dpi=300)
    plt.close()
