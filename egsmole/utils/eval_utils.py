from egsmole.trainer.trainer import Trainer  # your LightningModule

import os
from hydra.utils import instantiate
from torch.utils.data import DataLoader, Dataset, Subset  # for typing
from typing import List, Dict, Tuple, Any
import torch
import h5py
from egsmole.utils import cc_utils
import numpy as np
from egsmole.utils.chkfile_utils import load_mf
from egsmole.utils.typedefs import MOL

import time
import pandas as pd
from tqdm.auto import tqdm

from pyscf import scf

# for prediction step
has_gpu4pyscf = False
try:
    # raise ImportError  # --- IGNORE ---
    from gpu4pyscf.cc import ccsd_incore as cc
    from gpu4pyscf import mp

    has_gpu4pyscf = True
except ImportError:
    print("gpu4pyscf not found, proceeding with regular pyscf.")
    from pyscf import cc, mp

    pass

MAX_MEM = 100000

### CCSD settings presets ###
# defaults below, matches pyscf/cc/ccsd.py:CCSDBase
cc_settings_default = {
    "conv_tol": 1e-7,
    "conv_tol_normt": 1e-5,
    "diis_space": 6,
    "diis_start_cycle": 0,
    "max_cycle": 50,
    "verbose": 0,
    "max_memory": MAX_MEM,
}

# this is for chemical accuracy (~1 kcal/mol), just for convergence cycles comparison
cc_settings_chemical_accuracy = {
    "conv_tol": 1e-3,
    "conv_tol_normt": 1e-3,
    "diis_space": 1,
    "diis_start_cycle": 50,
    "max_cycle": 50,
    "verbose": 0,
    "max_memory": MAX_MEM,
    "diis": None,
}

# this is for quick testing, turns off diis for less mem req
cc_settings_intermediate = {
    "conv_tol": 1e-5,
    "conv_tol_normt": 1e-3,
    "diis_space": 1,
    "diis_start_cycle": 50,
    "max_cycle": 50,
    "verbose": 0,
    "max_memory": MAX_MEM,
    "diis": None,
}


def initialize_dataloader(
    model: Trainer,
    dataset_path: str | None = None,
    prep_data: bool = False,
    max_samples: int | None = None,
    num_workers: int | None = None,
) -> DataLoader:
    """
    Initializes a dataloader for the given model from the specified dataset path.
    :param model: The model instance that contains the configuration.
    :param dataset_path: Path to the dataset. If None, uses the path from the
    model's configuration.
    from the model's configuration.
    :param prep_data: If True, preprocess the data before creating the dataloader.
    :param max_samples: If specified, limits the dataset to the first max_samples samples.

    :return: The initialized dataloader.
    """
    # You can modify the config before instantiation like this:
    dataset_cfg = model.config.dataset.copy()
    dataset_cfg.dataset_path = (
        dataset_path if dataset_path is not None else dataset_cfg.dataset_path
    )

    data_prep_cfg = dataset_cfg.dataprep
    data_prep_cfg.dataset_path = (
        dataset_path if dataset_path is not None else data_prep_cfg.dataset_path
    )

    if num_workers is not None:
        print(f"num workers for dataprep before change: {data_prep_cfg.num_workers}")
        print(f"num workers for dataset before change: {dataset_cfg.num_workers}")
        data_prep_cfg.num_workers = num_workers
        dataset_cfg.num_workers = num_workers
        print(f"num workers for data prep after change: {data_prep_cfg.num_workers}")
        print(f"num workers for dataset after change: {dataset_cfg.num_workers}")

    if prep_data:
        this_dataprep = instantiate(data_prep_cfg)
        this_dataprep.run()

    # Instantiate the dataset
    this_dataset = instantiate(dataset_cfg)

    # updating the dataset with the model's dataset attributes
    this_dataset.t2_diff_mean = model.mean_t2
    this_dataset.t2_diff_scale = model.scale_t2
    this_dataset.t1_ccsd_mean = model.mean_t1
    this_dataset.t1_ccsd_scale = model.scale_t1

    dataloader = model.initialize_dataloader(this_dataset, shuffle=False)

    if max_samples is not None:
        # this is a bit hacky, but works for our custom dataset
        # breaks if we shuffle the dataset
        print(f"Limiting dataset to first {max_samples} samples.")
        dataloader.dataset.n_files = min(max_samples, len(dataloader.dataset))

    return dataloader


def build_inv_folder_table(dataset_path: str) -> Dict[int, str]:
    """Build index->folder_name mapping for new-style datasets.

    Scans '<dataset_path>/data_<int>/' folders and returns {0: 'data_<id0>', 1: 'data_<id1>', ...}
    sorted by the numeric <int>.
    """
    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset directory not found: {dataset_path}")

    folders = sorted(
        (
            folder
            for folder in os.listdir(dataset_path)
            if os.path.isdir(os.path.join(dataset_path, folder))
            and folder.startswith("data_")
            and folder.split("_")[-1].isdigit()
        ),
        key=lambda x: int(x.split("_")[-1]),
    )
    return {i: folder for i, folder in enumerate(folders)}


def _get_folder_idx(dataset, idx: int) -> int:
    """Return numeric folder id used in 'data_<id>' and 'mol_<id>.chk'.

    Uses MODataset semantics via `directory_indices`. Also supports Subset.
    """
    if isinstance(dataset, Subset):
        base_idx = int(dataset.indices[idx])
        return _get_folder_idx(dataset.dataset, base_idx)

    if hasattr(dataset, "directory_indices"):
        return int(dataset.directory_indices[idx])

    raise AttributeError(
        "Dataset must expose `directory_indices` to map sample idx -> mol_<id>.chk"
    )


def _get_chk_path(dataset: Dataset | Subset, idx: int) -> str:
    """Return full path to chk file for given sample idx."""
    folder_idx = _get_folder_idx(dataset, idx)
    if isinstance(dataset, Subset):
        base_dataset = dataset.dataset
    elif isinstance(dataset, Dataset):
        base_dataset = dataset
    else:
        raise TypeError("Unsupported dataset type")

    dataset_path = base_dataset.dataset_path
    data_dir_prefix = base_dataset.data_dir_prefix

    chk_path = f"{dataset_path}/{data_dir_prefix}{folder_idx}/mol_{folder_idx}.chk"

    if not os.path.isfile(chk_path):
        raise FileNotFoundError(f"chk_path not found: {chk_path}")
    else:
        return chk_path


def count_iters(
    cc_obj: cc.CCSD,
    *,
    t1: np.ndarray | None = None,
    t2: np.ndarray | None = None,
    tag: str = "with",
) -> Tuple[cc.CCSD, List[float]]:

    iters = {"n": 0}  # dict to be mutable in closure
    corr_trace = []

    # first print is iter 0 (so before any updates, approx MP2 energy)
    def cb(envs):
        # print("iters", iters["n"])
        t1_it, t2_it = envs.get("t1"), envs.get("t2")
        if t1_it is not None and t2_it is not None:
            e_corr_iter = float(cc_obj.energy(t1=t1_it, t2=t2_it))
            # print("e_corr_iter", e_corr_iter)
            corr_trace.append(e_corr_iter)
            # print(f"[{tag} iter {iters['n']}] E_corr={e_corr_iter:.12f}")
        iters["n"] += 1

    cc_obj.callback = cb
    cc_obj.kernel(t1=t1, t2=t2)

    # the above doesn't do the last energy (converged), so let's do that here:-
    e_corr_iter = float(cc_obj.energy(t1=cc_obj.t1, t2=cc_obj.t2))
    corr_trace.append(e_corr_iter)
    # print(f"[{tag} iter {iters['n']}] E_corr={e_corr_iter:.12f}")

    return cc_obj, corr_trace


def reconstruct_canonical_from_local_predictions_torch(
    mf: scf.rhf.RHF,
    chkfile: str,
    t1_pred: torch.Tensor,
    t2_pred: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """- We take in t1_pred and t2_pred localized
    - We load the full localized t2 from chkfile to recover frozen-core blocks
    - Add the frozen-core block back to the predicted t2, finally canonicalize
    - We give back t1_can and t2_can"""

    # strip batch if it's there
    if t1_pred.dim() == 3:
        t1_loc = t1_pred.squeeze(0)
    else:
        t1_loc = t1_pred
    if t2_pred.dim() == 5:
        t2_loc_act = t2_pred.squeeze(0)
    else:
        t2_loc_act = t2_pred

    dtype = t1_loc.dtype
    device = t1_loc.device

    # read canonical and localized MOs
    ovlp = torch.as_tensor(mf.mol.intor("int1e_ovlp"), dtype=dtype, device=device)
    with h5py.File(chkfile, "r") as f:
        C_can = torch.as_tensor(f["scf/mo_coeff"][:], dtype=dtype, device=device)
        C_loc = torch.as_tensor(f["scf/mo_coeff_loc"][:], dtype=dtype, device=device)

    # temporary, we need to get the frozen core part, which is not saved in checkfile anymore
    
    # hack #1: run CCSD
    # mycc = cc.CCSD(mf)
    # for attr, value in cc_settings_default.items():
    #     setattr(mycc, attr, value)
    # mycc.kernel()
    # t1_gt, t2_gt = mycc.t1, mycc.t2

    # hack #2: run MP2 and plut that back inside
    mymp = mp.MP2(mf)
    mymp.verbose = 0
    mymp.max_memory = MAX_MEM
    mymp.kernel()
    t2_gt = mymp.t2
    t2_gt = torch.tensor(t2_gt, dtype=dtype, device=device)

    t2_loc_full = cc_utils.transform_t2_tensor(
        mf.mol, t2_gt, C_can, C_loc, t2_gt.shape[0], ovlp=ovlp
    )

    # sanity check
    nocc_full = t2_loc_full.shape[0]
    nocc_act = t2_loc_act.shape[0]
    nvir = t2_loc_act.shape[-1]
    n_frozen = nocc_full - nocc_act
    assert n_frozen >= 0, "Active occ larger than full occ?"

    # rebuild full localized t2
    t2_loc_full_splice = t2_loc_full.to(device=device, dtype=dtype).clone()
    t2_loc_full_splice[n_frozen:, n_frozen:, :, :] = t2_loc_act

    # rebuild full localized t1
    t1_loc_full = torch.zeros((nocc_full, nvir), device=device, dtype=dtype)
    t1_loc_full[n_frozen:, :] = t1_loc

    # backtransform to canonical
    t2_can, t1_can = cc_utils.transform_t2_tensor(
        mf.mol,
        t2_loc_full_splice,
        C_loc,
        C_can,
        nocc_full,
        ovlp=ovlp,
        t1=t1_loc_full,
    )

    return t1_can, t2_can


def cc_cycle_reduction_ml(model, dataloader, cc_settings=cc_settings_chemical_accuracy):
    # Prepare results DataFrame early (object dtype for list-like entries)
    n_rows = len(dataloader)
    df = pd.DataFrame(
        index=range(n_rows),
        columns=[
            "trace_with_ml_guess",
        ],
        dtype=object,
    )
    # Loop over all data
    model.eval()
    for idx, sample in enumerate(
        tqdm(
            dataloader, total=len(dataloader), desc="CC cycle reduction", unit="sample"
        )
    ):
        sample = {k: v.to(model.device) for k, v in sample.items()}
        model.process_batch(sample)
        # get our predicted t1 and t2 (localized, active space only)
        with torch.no_grad():
            t1_pred, t2_pred = model.predict_step(sample, batch_idx=idx)

        t1_pred = t1_pred.squeeze(0)
        t2_pred = t2_pred.squeeze(0)

        chk_path = _get_chk_path(dataloader.dataset, idx)
        mf = load_mf(chk_path)
        if has_gpu4pyscf:
            mf = mf.to_gpu()

        # canonicalize + reinsert frozen core
        t1_full_can, t2_full_can = reconstruct_canonical_from_local_predictions_torch(
            mf, chk_path, t1_pred, t2_pred
        )

        # turn t1_full_can and t2_full_can into numpy for gpu4pyscf compatibility
        t1_full_can = t1_full_can.cpu().numpy()
        t2_full_can = t2_full_can.cpu().numpy()

        # just check for sanity that shapes must match this SCF occupied/virtual
        nocc = np.count_nonzero(mf.mo_occ > 0)
        nvir = mf.mo_coeff.shape[1] - nocc
        assert t1_full_can.shape == (nocc, nvir), (
            f"T1 shape {t1_full_can.shape} != ({nocc},{nvir})"
        )
        assert t2_full_can.shape == (nocc, nocc, nvir, nvir), (
            f"T2 shape {t2_full_can.shape} != ({nocc},{nocc},{nvir},{nvir})"
        )

        # WITH PREDICTED T1 AND T2 AMPLITUDES
        mycc_with_ml_guess = cc.CCSD(mf)
        for attr, value in cc_settings.items():
            setattr(mycc_with_ml_guess, attr, value)

        mycc_with_ml_guess, trace_with_ml_guess = count_iters(
            mycc_with_ml_guess,
            t1=t1_full_can,
            t2=t2_full_can,
            tag="with ML",
        )

        # e_corr_ml_guess = float(mycc_with_ml_guess.e_corr)
        # e_tot_ml_guess = e_hf + e_corr_ml_guess
        # print(f"[with ML guess] E_tot = {e_tot_ml_guess:.12f} E_corr = {e_corr_ml_guess:.12f}  iterations = {niter_ml_guess}")

        # Fill DataFrame row
        df.loc[
            idx,
            [
                "trace_with_ml_guess",
            ],
        ] = [
            np.asarray(trace_with_ml_guess, dtype=float).tolist(),
        ]

    # print total average iteration reduction
    iters_with_ml = df["trace_with_ml_guess"].map(len)
    average_iters_with_ml_guess = (
        float(iters_with_ml.mean()) if len(iters_with_ml) > 0 else 0.0
    )

    print(f"Average iterations with prediction: {average_iters_with_ml_guess:.2f}")

    results_dict = {
        "per_sample": df.to_dict(orient="records"),
        "final_results": {
            "avg_iters_with_ml_guess": float(average_iters_with_ml_guess),
        },
        "cc_settings": cc_settings,
    }
    return results_dict


def cc_cycle_reduction_default(
    dataset_path: str,
    inv_folder_table: Dict[int, str] = None,
    cc_settings: Dict = cc_settings_chemical_accuracy,
):
    # invert hash table
    inv_folder_table = build_inv_folder_table(dataset_path)

    # Prepare results DataFrame early (object dtype for list-like entries)
    n_rows = len(inv_folder_table)
    df = pd.DataFrame(
        index=range(n_rows),
        columns=[
            "trace_default_guess",
            "ground_truth_e_corr",
        ],
        dtype=object,
    )
    # Loop over all data
    for idx, folder_name in inv_folder_table.items():
        ## prepare pyscf mf object:
        folder_idx = int(folder_name.split("_")[-1])
        chk_path = f"{dataset_path}/data_{folder_idx}/mol_{folder_idx}.chk"
        if not os.path.isfile(chk_path):
            raise FileNotFoundError(f"chk_path not found: {chk_path}")
        mf = load_mf(chk_path)
        e_hf = mf.e_tot
        if has_gpu4pyscf:
            mf = mf.to_gpu()

        # WITHOUT PREDICTIONS
        mycc_default_guess = cc.CCSD(mf)
        for attr, value in cc_settings.items():
            setattr(mycc_default_guess, attr, value)

        mycc_default_guess, trace_default_guess = count_iters(
            mycc_default_guess, tag="default"
        )
        # e_corr_default_guess = float(mycc_default_guess.e_corr)
        # e_tot_default_guess = e_hf + e_corr_default_guess
        # print(
        #     f"[default guess]  E_tot = {e_tot_default_guess:.12f} E_corr = {e_corr_default_guess:.12f}  iterations = {niter_default_guess}"
        # )

        # now properly converge to get ground truth e_corr energies
        mycc_default_guess.callback = None
        mycc_default_guess.conv_tol = 1e-7
        mycc_default_guess.conv_tol_normt = 1e-5
        mycc_default_guess.kernel()
        e_corr_groundtruth = mycc_default_guess.e_corr
        mycc_default_guess = None  # free memory

        trace_default_guess = np.asarray(trace_default_guess, dtype=float).tolist()
        row = {
            "trace_default_guess": trace_default_guess,
            "ground_truth_e_corr": float(e_corr_groundtruth),
        }
        # Fill DataFrame row
        df.loc[idx, list(row.keys())] = list(row.values())

    # print total average iteration reduction
    iters_default = df["trace_default_guess"].map(len)
    average_iters_default_guess = (
        float(iters_default.mean()) if len(iters_default) > 0 else 0.0
    )

    print(f"Average iterations without prediction: {average_iters_default_guess:.2f}")

    results_dict = {
        "per_sample": df.to_dict(orient="records"),
        "final_results": {
            "avg_iters_default_guess": float(average_iters_default_guess),
        },
        "cc_settings": cc_settings,
    }
    return results_dict


def cc_timing_function(mf, cc_settings):
    # now do normal CCSD
    mycc = cc.CCSD(mf)
    for attr, value in cc_settings.items():
        setattr(mycc, attr, value)

    start_time_cc = time.time()
    mycc.kernel()
    end_time_cc = time.time()
    return end_time_cc - start_time_cc


def mp_timing_function(mf):
    ## start ML prediction
    start_time_mp2 = time.time()
    mpsolver = mp.MP2(mf)
    mpsolver.max_memory = 100000
    mpsolver.verbose = 0
    # get OOVV integrals
    # eris = mpsolver.ao2mo(mf.mo_coeff)
    # instead just run mp2
    mpsolver.kernel()
    end_time_mp2 = time.time()
    return end_time_mp2 - start_time_mp2


def ml_timing_function(model: Trainer, sample: Dict[str, torch.Tensor], idx: int):
    sample = {k: v.to(model.device) for k, v in sample.items()}
    model.process_batch(sample)
    start_time_ml = time.time()
    # get our predicted t1 and t2 (localized, active space only)
    with torch.no_grad():
        t1_pred, t2_pred = model.predict_step(sample, batch_idx=idx)
    end_time_ml = time.time()

    sample = {k: v.to("cpu") for k, v in sample.items()}
    sample = None  # free memory
    torch.cuda.empty_cache()

    t1_pred = t1_pred.squeeze(0)
    t2_pred = t2_pred.squeeze(0)

    return end_time_ml - start_time_ml


# this is left here in case we need to time integrals transformation + MP2 prediction
# separately from ML prediction time, but for now we just lump it together in ml_timing_function
def ml_mp2_timing_function(
    model: Trainer, mf, sample: Dict[str, torch.Tensor], idx: int
):
    ## start ML prediction
    start_time_mp2 = time.time()
    mpsolver = mp.MP2(mf)
    mpsolver.max_memory = MAX_MEM
    mpsolver.verbose = 0
    # get OOVV integrals
    # eris = mpsolver.ao2mo(mf.mo_coeff)
    # instead just run mp2
    mpsolver.kernel()
    end_time_mp2 = time.time()
    mpsolver = None  # free memory

    ml_time_delta = ml_timing_function(model, sample, idx)
    return end_time_mp2 - start_time_mp2, ml_time_delta


def ml_timing(
    model: Trainer,
    dataloader: DataLoader,
    warmup_loop: bool = True,
):
    # Preallocate timings DataFrame
    n_rows = len(dataloader)
    df = pd.DataFrame(
        index=range(n_rows),
        columns=[
            "nbasis",
            "ml_time",
            "ml_only_time",
            "mp2_only_time",
        ],
        dtype=float,
    )
    # Loop over all data
    model.eval()

    if warmup_loop:
        # warmup loop
        for idx, sample in enumerate(
            tqdm(dataloader, total=len(dataloader), desc="warmup loop", unit="sample")
        ):
            ## prepare pyscf mf object:
            chk_path = _get_chk_path(dataloader.dataset, idx)
            ml_timing_function(model, sample, idx)

    torch.cuda.empty_cache()

    for idx, sample in enumerate(
        tqdm(dataloader, total=len(dataloader), desc="timing ML", unit="sample")
    ):
        ## prepare pyscf mf object:
        chk_path = _get_chk_path(dataloader.dataset, idx)
        mf = load_mf(chk_path)
        # if has_gpu4pyscf:
        #     mf = mf.to_gpu()

        ml_only_timing = ml_timing_function(model, sample, idx)

        # optional, include mp2 also:
        # if enabled, need to also do to_gpu() above
        # mp2_only_timing, ml_only_timing = ml_mp2_timing_function(model, mf, sample, idx)
        # ml_timing = ml_only_timing + mp2_only_timing

        # Fill DataFrame row
        df.loc[
            idx,
            [
                "nbasis",
                # "ml_time",
                "ml_only_time",
                # "mp2_only_time",
            ],
        ] = [
            float(mf.mol.nao_nr()),
            # float(ml_time),
            float(ml_only_timing),
            # float(mp2_only_timing),
        ]

    # aggregate sum speedup:
    total_ml_time = float(df["ml_only_time"].sum()) if len(df) > 0 else 0.0
    print(f"Total ML time: {total_ml_time:.2f} s")

    results_dict = {
        "nbasis_list": df["nbasis"].astype(int).tolist(),
        # "ml_timings": df["ml_time"].astype(float).tolist(),
        "ml_only_timings": df["ml_only_time"].astype(float).tolist(),
        # "mp2_only_timings": df["mp2_only_time"].astype(float).tolist(),
    }

    return results_dict


def cc_timing(
    dataset_path: str,
    inv_folder_table: Dict[int, str],
    cc_settings=cc_settings_intermediate,
):
    # Preallocate timings DataFrame
    n_rows = len(inv_folder_table)
    df = pd.DataFrame(
        index=range(n_rows),
        columns=[
            "nbasis",
            "mp2_only_time",
            "cc_time",
        ],
        dtype=float,
    )

    if not has_gpu4pyscf:
        print("This function should time gpu4pyscf CCSD, but you are running on CPU")

    for idx, folder_name in inv_folder_table.items():
        ## prepare pyscf mf object:
        folder_idx = int(folder_name.split("_")[-1])
        chk = f"{dataset_path}/data_{folder_idx}/mol_{folder_idx}.chk"
        if not os.path.isfile(chk):
            raise FileNotFoundError(f"chk not found: {chk}")
        mf = load_mf(chk)
        if has_gpu4pyscf:
            mf = mf.to_gpu()

        nbasis = mf.mol.nao_nr()

        mp2_only_timing = mp_timing_function(mf)
        print(f"MP2 time: {mp2_only_timing:.2f} s")

        cc_timing = cc_timing_function(mf, cc_settings)
        print(f"CCSD time: {cc_timing:.2f} s")
        # Fill DataFrame row
        df.loc[
            idx,
            [
                "nbasis",
                "mp2_only_time",
                "cc_time",
            ],
        ] = [
            float(nbasis),
            float(mp2_only_timing),
            float(cc_timing),
        ]

    # Prepare serializable results (plotting handled in separate script)
    df.reset_index(drop=True, inplace=True)

    # aggregate sum speedup:
    total_cc_time = float(df["cc_time"].sum()) if len(df) > 0 else 0.0
    print(f"Total CCSD time: {total_cc_time:.2f} s")

    results_dict = {
        "nbasis_list": df["nbasis"].astype(int).tolist(),
        "mp2_only_timings": df["mp2_only_time"].astype(float).tolist(),
        "cc_timings": df["cc_time"].astype(float).tolist(),
        "cc_settings": cc_settings,
    }
    return results_dict


def cc_dipole(model, dataloader):
    # Preallocate results DataFrame early (object dtype for list-like dipoles)
    n_rows = len(dataloader)
    df = pd.DataFrame(
        index=range(n_rows),
        columns=[
            "ml_dipole",
            "gt_dipole",
            "mp2_dipole",
            "mag_diff",
        ],
        dtype=object,
    )
    # Loop over all data
    model.eval()
    for idx, sample in enumerate(
        tqdm(dataloader, total=len(dataloader), desc="CC dipole", unit="sample")
    ):
        ## prepare pyscf mf object:
        chk_path = _get_chk_path(dataloader.dataset, idx)
        mf = load_mf(chk_path)
        if has_gpu4pyscf:
            mf = mf.to_gpu()

        sample = {k: v.to(model.device) for k, v in sample.items()}
        model.process_batch(sample)
        # get our predicted t1 and t2 (localized, active space only)
        with torch.no_grad():
            t1_pred, t2_pred = model.predict_step(sample, batch_idx=idx)

        t1_pred = t1_pred.squeeze(0)
        t2_pred = t2_pred.squeeze(0)

        t1_full_can, t2_full_can = reconstruct_canonical_from_local_predictions_torch(
            mf, chk_path, t1_pred, t2_pred
        )
        t1_gt_full_can, t2_gt_full_can = (
            reconstruct_canonical_from_local_predictions_torch(
                mf, chk_path, sample["t1_ccsd"], sample["t2_ccsd"]
            )
        )

        ml_density = cc_utils.xccsd_density_torch(
            mf, t1_full_can, t2_full_can, ao_repr=True
        )
        gt_density = cc_utils.xccsd_density_torch(
            mf, t1_gt_full_can, t2_gt_full_can, ao_repr=True
        )

        # get MP2 density for reference:
        if has_gpu4pyscf:
            mf_gpu = mf.to_gpu()
        else:
            mf_gpu = mf
        mymp = mp.MP2(mf_gpu)
        mymp.verbose = 0
        mymp.kernel()
        t2_mp2 = mymp.t2
        t2_mp2 = torch.as_tensor(
            t2_mp2, dtype=t2_gt_full_can.dtype, device=t2_gt_full_can.device
        )
        mp2_density = cc_utils.xccsd_density_torch(
            mf, torch.zeros_like(t1_full_can), t2_mp2, ao_repr=True
        )
        # this is because if t1=0, then the XCCSD density formula reduces to the MP2 one

        if has_gpu4pyscf:
            # gpu4pyscf needs cupy arrays for dm in dip_moment(), otherwise crashes
            import cupy

            ml_density = cupy.array(ml_density)
            gt_density = cupy.array(gt_density)
            mp2_density = cupy.array(mp2_density)

        ml_dipole = mf.dip_moment(mf.mol, dm=ml_density, verbose=0)
        gt_dipole = mf.dip_moment(mf.mol, dm=gt_density, verbose=0)
        # print(f"Sample {idx}: ML Dipole = {ml_dipole}, GT Dipole = {gt_dipole}, Diff = {np.array(ml_dipole) - np.array(gt_dipole)}")
        mp2_dipole = mf.dip_moment(mf.mol, dm=mp2_density, verbose=0)

        dipole_diff_mag = float(
            np.linalg.norm(np.asarray(ml_dipole) - np.asarray(gt_dipole))
        )
        # Fill DataFrame row
        df.loc[
            idx,
            [
                "ml_dipole",
                "gt_dipole",
                "mp2_dipole",
                "mag_diff",
            ],
        ] = [
            np.asarray(ml_dipole, dtype=float).tolist(),
            np.asarray(gt_dipole, dtype=float).tolist(),
            np.asarray(mp2_dipole, dtype=float).tolist(),
            float(dipole_diff_mag),
        ]

    average_mag_diff = (
        float(pd.Series(df["mag_diff"]).astype(float).mean()) if len(df) > 0 else 0.0
    )
    std_mag_diff = (
        float(pd.Series(df["mag_diff"]).astype(float).std()) if len(df) > 0 else 0.0
    )

    print(f"Average Dipole Magnitude Difference: {average_mag_diff:.6f} a.u.")
    print(f"Std Dev of Dipole Magnitude Difference: {std_mag_diff:.6f} a.u.")

    results_dict = {
        "ml_dipoles": df["ml_dipole"].tolist(),
        "gt_dipoles": df["gt_dipole"].tolist(),
        "mp2_dipoles": df["mp2_dipole"].tolist(),
        "mag_diff": pd.Series(df["mag_diff"]).astype(float).tolist(),
        "final_results": {
            "avg_mag_diff": float(average_mag_diff) if len(df) > 0 else 0.0,
            "std_mag_diff": float(std_mag_diff) if len(df) > 0 else 0.0,
        },
    }

    return results_dict


def cc_rdm_diff(model, dataloader):
    # Preallocate results DataFrame early (object dtype for list-like dipoles)
    n_rows = len(dataloader)
    df = pd.DataFrame(
        index=range(n_rows),
        columns=[
            "ml_rdm_error",
            "mp2_rdm_error",
            "hf_rdm_error",
            "hf_mp2_rdm_diff",
        ],
        dtype=object,
    )
    # Loop over all data
    model.eval()
    for idx, sample in enumerate(
        tqdm(dataloader, total=len(dataloader), desc="RDM diff", unit="sample")
    ):
        ## prepare pyscf mf object:
        chk_path = _get_chk_path(dataloader.dataset, idx)
        mf = load_mf(chk_path)
        if has_gpu4pyscf:
            mf = mf.to_gpu()

        sample = {k: v.to(model.device) for k, v in sample.items()}
        model.process_batch(sample)
        # get our predicted t1 and t2 (localized, active space only)
        with torch.no_grad():
            t1_pred, t2_pred = model.predict_step(sample, batch_idx=idx)

        t1_pred = t1_pred.squeeze(0)
        t2_pred = t2_pred.squeeze(0)

        t1_pred, t2_pred = reconstruct_canonical_from_local_predictions_torch(
            mf, chk_path, t1_pred, t2_pred
        )
        ml_density = cc_utils.xccsd_density_torch(mf, t1_pred, t2_pred, ao_repr=True)

        t1_gt, t2_gt = sample["t1_ccsd"], sample["t2_ccsd"]
        t1_gt, t2_gt = reconstruct_canonical_from_local_predictions_torch(
            mf, chk_path, t1_gt, t2_gt
        )
        gt_density = cc_utils.xccsd_density_torch(mf, t1_gt, t2_gt, ao_repr=True)

        # get MP2 density for reference:
        mymp = mp.MP2(mf)
        mymp.verbose = 0
        mymp.kernel()
        t2_mp2 = mymp.t2
        t2_mp2 = torch.as_tensor(t2_mp2, dtype=t2_gt.dtype, device=t2_gt.device)

        mp2_density = cc_utils.xccsd_density_torch(
            mf=mf,
            t1=torch.zeros_like(t1_gt, dtype=t1_gt.dtype, device=t1_gt.device),
            t2=torch.tensor(t2_mp2, dtype=t2_gt.dtype, device=t2_gt.device),
            ao_repr=True,
        )
        # this is because if t1=0, then the XCCSD density formula reduces to the MP2 one
        hf_density = mf.make_rdm1()
        if has_gpu4pyscf:
            hf_density = np.array(hf_density.get())

        # compute RDM errors (Frobenius norm of difference)
        ml_rdm_error = np.linalg.norm(ml_density - gt_density, ord="fro")
        mp2_rdm_error = np.linalg.norm(mp2_density - gt_density, ord="fro")
        hf_rdm_error = np.linalg.norm(hf_density - gt_density, ord="fro")
        hf_mp2_rdm_diff = np.linalg.norm(hf_density - mp2_density, ord="fro")

        # Fill DataFrame row
        df.loc[
            idx,
            [
                "ml_rdm_error",
                "mp2_rdm_error",
                "hf_rdm_error",
                "hf_mp2_rdm_diff",
            ],
        ] = [
            float(ml_rdm_error),
            float(mp2_rdm_error),
            float(hf_rdm_error),
            float(hf_mp2_rdm_diff),
        ]

    average_ml_rdm_error = (
        float(pd.Series(df["ml_rdm_error"]).astype(float).mean())
        if len(df) > 0
        else 0.0
    )
    average_mp2_rdm_error = (
        float(pd.Series(df["mp2_rdm_error"]).astype(float).mean())
        if len(df) > 0
        else 0.0
    )

    print(f"Average ML RDM Error: {average_ml_rdm_error:.6f} a.u.")
    print(f"Average MP2 RDM Error: {average_mp2_rdm_error:.6f} a.u.")

    results_dict = {
        "ml_rdm_errors": pd.Series(df["ml_rdm_error"]).astype(float).tolist(),
        "mp2_rdm_errors": pd.Series(df["mp2_rdm_error"]).astype(float).tolist(),
        "hf_rdm_errors": pd.Series(df["hf_rdm_error"]).astype(float).tolist(),
        "hf_mp2_rdm_diffs": pd.Series(df["hf_mp2_rdm_diff"]).astype(float).tolist(),
        "final_results": {
            "avg_ml_rdm_error": float(average_ml_rdm_error) if len(df) > 0 else 0.0,
            "avg_mp2_rdm_error": float(average_mp2_rdm_error) if len(df) > 0 else 0.0,
        },
    }

    return results_dict


def run_uhf(mol: MOL) -> Tuple[float, float]:
    mf_uhf = scf.UHF(mol)
    mf_uhf.verbose = 0
    mf_uhf.max_memory = 16000
    mf_uhf.kernel()
    mo_stability, _, stable, _ = mf_uhf.stability(verbose=0, return_status=True)
    # print("Is the initial UHF solution stable?", stable)
    maxiters = 5
    niters = 0
    while not stable and niters < maxiters:
        dm_stability = mf_uhf.make_rdm1(mo_stability, mf_uhf.mo_occ)
        mf_uhf = mf_uhf.run(dm_stability)
        mo_stability, _, stable, _ = mf_uhf.stability(verbose=0, return_status=True)
        niters += 1

    e_uhf = mf_uhf.e_tot
    ssquared = mf_uhf.spin_square()[0]
    return e_uhf, ssquared


def all_energy_evals(
    model: Trainer,
    dataloader: DataLoader,
) -> List[Dict]:
    """
    Evaluates CCSD energies using the model's predictions on the given dataloader.

    :param model: the lightning model
    :param dataloader: MOdataloader
    :param dataset_inpath: string path to dataset (for loading chk files)
    :param use_fc: bool to use frozen core or not in the CCSD energy evaluation.
    """
    # Prediction steps
    n_rows = len(dataloader)
    df = pd.DataFrame(
        index=range(n_rows),
        columns=[
            "e_hf",
            "e_uhf",
            "ssquared",
            "e_corr_mp2",
            "e_corr_groundtruth",
            "e_corr_ml_guess",
        ],
        dtype=float,
    )
    # Loop over all data
    model.eval()
    for idx, sample in enumerate(dataloader):
        sample = {k: v.to(model.device) for k, v in sample.items()}
        model.process_batch(sample)
        # get our predicted t1 and t2 (localized, active space only)
        with torch.no_grad():
            t1_pred, t2_pred = model.predict_step(sample, batch_idx=idx)

        chk_path = _get_chk_path(dataloader.dataset, idx)
        mf = load_mf(chk_path)
        mol = mf.mol
        e_hf = mf.e_tot

        e_uhf, ssquared = run_uhf(mol)

        e_corr_ml_guess = cc_utils.calculate_ccsd_energy(
            t1_pred, t2_pred, sample["integral_2p"]
        )
        e_corr_ml_guess = e_corr_ml_guess.squeeze(0)
        e_corr_ccsd = sample["e_corr_ccsd"].item()
        e_corr_mp2 = sample["e_corr_mp2"].item()

        row = {
            "e_hf": float(e_hf),
            "e_uhf": float(e_uhf),
            "ssquared": float(ssquared),
            "e_corr_mp2": float(e_corr_mp2),
            "e_corr_groundtruth": float(e_corr_ccsd),
            "e_corr_ml_guess": float(e_corr_ml_guess),
        }
        df.loc[idx, list(row.keys())] = list(row.values())

    results = {col: df[col].tolist() for col in df.columns}
    return results
