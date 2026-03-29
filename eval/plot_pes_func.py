"""plot_pes_func.py

Configuration-driven plotting of potential energy surfaces (PES) for various scans
(stretching / dihedral / reaction coordinate).

Inputs:
 * JSON file for MoLe results (benchmark_result.json)
 * CSV file for MACE predictions (mace_predictions.csv)

The plotting logic is unified in `plot_scan()`. All scan-specific differences live
in `SCANS` as declarative specs.
"""

import os
from dataclasses import dataclass, replace
from typing import Callable, Optional, Sequence, Union

import numpy as np

from plot_utils import (
    process_comparison_results,
    cc_comparison_from_json,
    cc_from_mace,
    plot_energy_error_stretching,
    plot_energies_stretching,
    plot_energy_and_error_stretching,
)


@dataclass(frozen=True)
class ScanSpec:
    x_values: Union[Sequence[float], np.ndarray]
    starting_idx: int
    ending_idx: int

    xlabel: str

    @property
    def ylabel(self) -> str:
        if self.shift_to_minimum:
            return "Relative Energy (mHartree)"
        else:
            return "Total Energy (Hartree)"

    ylabel_error: str = "Energy Error (mHartree)"
    plt_title: Optional[str] = None

    shift_to_minimum: bool = False
    set_cf_point_none: bool = False

    mace_data_label_override: Optional[str] = None

    plot_inset: bool = True
    show_mp2: bool = True
    # figsize: tuple[float, float] = (10, 6)
    figsize: tuple[float, float] = (6, 3.6)

    # out_suffix: str = ""
    out_suffix: str = "_big"
    postprocess: Optional[Callable[[dict], None]] = None
    reorder_keys_by_x: Optional[Sequence[str]] = None


DIHEDRAL_KEYS_TO_REORDER = (
    "e_hf",
    "e_uhf",
    "e_corr_mp2",
    "e_corr_groundtruth",
    "e_corr_ml_guess",
    "e_corr_mace",
    "e_corr_mace_nomp2",
    "bond_length_values",
)

LABEL_BOND_X = "{bond_label} bond length (Å)"
TITLE_STRETCH = "Stretching {bond_label} Bond in {mol_label}"


DEFAULT_SCANS_SPECS: dict[str, ScanSpec] = {
    "stretch_ethane_cc": ScanSpec(
        x_values=np.linspace(-0.5, 1.0, 16) + 1.51918,
        starting_idx=0,
        ending_idx=12,
        xlabel=LABEL_BOND_X.format(bond_label="C-C"),
        plt_title=TITLE_STRETCH.format(bond_label="C-C", mol_label="Ethane"),
        set_cf_point_none=True,
    ),
    "stretch_propane_cc": ScanSpec(
        x_values=np.linspace(-0.5, 1.0, 16) + 1.51918,
        starting_idx=0,
        ending_idx=11,
        xlabel=LABEL_BOND_X.format(bond_label="C-C"),
        plt_title=TITLE_STRETCH.format(bond_label="C-C", mol_label="Propane"),
        mace_data_label_override="stretching_mol",  # placeholder
        shift_to_minimum=True,  # because the ref is wrong
    ),
    "stretch_methanol_co": ScanSpec(
        x_values=np.linspace(-0.5, 1.0, 16) + 1.4158,
        starting_idx=1,
        ending_idx=12,
        xlabel=LABEL_BOND_X.format(bond_label="C-O"),
        plt_title=TITLE_STRETCH.format(bond_label="C-O", mol_label="Methanol"),
    ),
    "stretch_methanol_oh": ScanSpec(
        x_values=np.linspace(-0.2, 0.8, 11) + 0.9723850317646812,
        starting_idx=0,
        ending_idx=8,
        xlabel=LABEL_BOND_X.format(bond_label="O-H"),
        plt_title=TITLE_STRETCH.format(bond_label="O-H", mol_label="Methanol"),
    ),
    "stretch_methanol_ch": ScanSpec(
        x_values=np.linspace(-0.2, 0.8, 11) + 1.0925152127087294,
        starting_idx=0,
        ending_idx=8,
        xlabel=LABEL_BOND_X.format(bond_label="C-H"),
        plt_title=TITLE_STRETCH.format(bond_label="C-H", mol_label="Methanol"),
    ),
    "stretch_ethane_ch": ScanSpec(
        x_values=np.linspace(-0.2, 0.8, 11) + 1.11039,
        starting_idx=0,
        ending_idx=11,
        xlabel=LABEL_BOND_X.format(bond_label="C-H"),
        plt_title=TITLE_STRETCH.format(bond_label="C-H", mol_label="Ethane"),
        mace_data_label_override="stretching_mol",  # placeholder
    ),
    "dihedral_butane": ScanSpec(
        x_values=(np.arange(-180, 181, 10) + 360) % 360,
        starting_idx=0,
        ending_idx=35,
        xlabel="Dihedral Angle (degrees)",
        plt_title="Dihedral Angle in Butane",
        reorder_keys_by_x=DIHEDRAL_KEYS_TO_REORDER,
    ),
    "rxn_diels_alder": ScanSpec(
        x_values=list(range(24)),
        starting_idx=0,
        ending_idx=23,
        xlabel="Reaction Coordinate (idx)",
        plt_title="Diels-Alder Reaction (Ethene + 1,3-Butadiene -> Cyclohexene)",
        set_cf_point_none=True,  # because everywhere is past cf?
    ),
    "rxn_chair_to_boat": ScanSpec(
        x_values=list(range(16)),
        starting_idx=0,
        ending_idx=15,
        xlabel="Reaction Coordinate (idx)",
        plt_title="Chair to Boat Conformations in Cyclohexane",
        set_cf_point_none=True,
    ),
}


def plot_scan(
    *,
    json_path: str,
    eval_key: str,
    mace_path: str,
    mace_nomp2_path: str | None,
    outdir: str,
    spec: ScanSpec,
) -> None:
    cc_results, tag, dataset_name = cc_comparison_from_json(json_path, eval_key)
    mace_label = spec.mace_data_label_override or dataset_name
    mace_results = cc_from_mace(results_path=mace_path, data_label=mace_label)
    mace_results_nomp2 = (
        cc_from_mace(results_path=mace_nomp2_path, data_label=mace_label)
        if mace_nomp2_path is not None
        else None
    )

    xvals = spec.x_values

    processed = process_comparison_results(
        cc_results,
        mace_results,
        mace_results_nomp2=mace_results_nomp2,
        bond_length_values=xvals,
        starting_idx=spec.starting_idx,
        ending_idx=spec.ending_idx,
        shift_to_minimum=spec.shift_to_minimum,
    )

    if spec.set_cf_point_none:
        processed["cf_point"] = None

    if spec.postprocess is not None:
        spec.postprocess(processed)

    if spec.reorder_keys_by_x is not None:
        idx = np.argsort(processed["bond_length_values"])
        for k in spec.reorder_keys_by_x:
            processed[k] = processed[k][idx]

    os.makedirs(outdir, exist_ok=True)

    plot_energies_stretching(
        processed_results=processed,
        outpath=os.path.join(outdir, f"energy_{tag}{spec.out_suffix}.png"),
        plt_title=spec.plt_title,
        xlabel=spec.xlabel,
        ylabel=spec.ylabel,
        ylabel_inset=spec.ylabel_error,
        plot_inset=spec.plot_inset,
        show_mp2=spec.show_mp2,
        figsize=spec.figsize,
    )

    plot_energy_error_stretching(
        processed_results=processed,
        outpath=os.path.join(outdir, f"energy_error_{tag}{spec.out_suffix}.png"),
        plt_title=spec.plt_title,
        xlabel=spec.xlabel,
        ylabel=spec.ylabel_error,
        ylabel_inset=spec.ylabel,
        plot_inset=spec.plot_inset,
        show_mp2=spec.show_mp2,
        figsize=spec.figsize,
    )

    # top plot for energy, bottom plot for error, shared x-axis
    plot_energy_and_error_stretching(
        processed_results=processed,
        outpath=os.path.join(outdir, f"energy_and_error_{tag}{spec.out_suffix}.png"),
        plt_title=spec.plt_title,
        xlabel=spec.xlabel,
        ylabel=spec.ylabel,
        ylabel_error=spec.ylabel_error,
        show_mp2=spec.show_mp2,
        figsize=spec.figsize,
    )


if __name__ == "__main__":
    json_path = "benchmark_result.json"
    outdir = os.path.join(
        os.path.dirname(os.path.abspath(json_path)), "plots"
    )
    mace_path = "mace_predictions.csv"
    mace_nomp2_path = "mace_predictions_nomp2.csv"

    # Butane dihedral
    dihedral_butane_spec = replace(
        DEFAULT_SCANS_SPECS["dihedral_butane"],
        # plt_title=None,
        plot_inset=False,
        show_mp2=False,
        shift_to_minimum=True,
        figsize=(6, 3.6),
        out_suffix="_big",
    )
    plot_scan(
        json_path=json_path,
        eval_key="202601161337_eval_results",
        mace_path=mace_path,
        mace_nomp2_path=mace_nomp2_path,
        outdir=outdir,
        spec=dihedral_butane_spec,
    )

    # Ethane C-C stretching
    plot_scan(
        json_path=json_path,
        eval_key="202601161335_eval_results",
        mace_path=mace_path,
        mace_nomp2_path=mace_nomp2_path,
        outdir=outdir,
        spec=DEFAULT_SCANS_SPECS["stretch_ethane_cc"],
    )

    # Methanol:
    methanol_keys = [
        "20260118233821_eval_results",
        "20260118234056_eval_results",
        "20260118234341_eval_results",
    ]
    methanol_specs = [
        "stretch_methanol_co",
        "stretch_methanol_oh",
        "stretch_methanol_ch",
    ]
    for k, sid in zip(methanol_keys, methanol_specs):
        plot_scan(
            json_path=json_path,
            eval_key=k,
            mace_path=mace_path,
            mace_nomp2_path=mace_nomp2_path,
            outdir=outdir,
            spec=DEFAULT_SCANS_SPECS[sid],
        )

    # Diels-Alder
    rxn_diels_alder = replace(
        DEFAULT_SCANS_SPECS["rxn_diels_alder"],
        # plt_title=None,
        plot_inset=False,
        show_mp2=False,
        shift_to_minimum=True,
        figsize=(6, 3.6),
        out_suffix="_big",
    )
    plot_scan(
        json_path=json_path,
        eval_key="20260126012412_eval_results",
        mace_path=mace_path,
        mace_nomp2_path=mace_nomp2_path,
        outdir=outdir,
        spec=rxn_diels_alder,
    )

    # Chair-to-boat
    rxn_chair_to_boat = replace(
        DEFAULT_SCANS_SPECS["rxn_chair_to_boat"],
        # plt_title=None,
        plot_inset=False,
        show_mp2=False,
        shift_to_minimum=True,
    )
    plot_scan(
        json_path=json_path,
        eval_key="20260126014230_eval_results",
        mace_path=mace_path,
        mace_nomp2_path=mace_nomp2_path,
        outdir=outdir,
        spec=rxn_chair_to_boat,
    )

    # Ethane C-H stretching
    plot_scan(
        json_path=json_path,
        eval_key="20260127184454_eval_results",
        mace_path=mace_path,
        mace_nomp2_path=mace_nomp2_path,
        outdir=outdir,
        spec=DEFAULT_SCANS_SPECS["stretch_ethane_ch"],
    )

    # Propane C-C stretching
    plot_scan(
        json_path=json_path,
        eval_key="20260119193842_eval_results",
        mace_path=mace_path,
        mace_nomp2_path=mace_nomp2_path,
        outdir=outdir,
        spec=DEFAULT_SCANS_SPECS["stretch_propane_cc"],
    )
