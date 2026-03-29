import argparse
from egsmole.trainer.trainer import Trainer  # your LightningModule

import os
import h5py
from egsmole.utils import hf_utils
import numpy as np
from egsmole.utils.chkfile_utils import load_mf
import pandas as pd
from tqdm import tqdm
from egsmole.utils.eval_utils import initialize_dataloader

def parser_helper():
    parser = argparse.ArgumentParser(description="Evaluate a model checkpoint on specified datasets.")
    parser.add_argument('--ckpt_path', type=str, required=True,
                  help='Path to the checkpoint directory.')
    parser.add_argument('--dataset_path', type=str, default="None",
                  help='''Dataset path (where the .pt files are). 
                    If left empty, uses the paths from the hydra config of the model.''')
    parser.add_argument('--dataset_inpath', type=str, default="None",
                  help='''Dataset path (where the .chk files are). 
                    If left empty, uses the paths from the hydra config of the model.''')
    default_dir_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval")
    parser.add_argument("--save_dir", type=str, default=default_dir_path, help="Directory to save evaluation results and logs")
    parser.add_argument('--max_samples', type=int, default=None,
                  help='Limit number of samples evaluated (head of dataset).')
    return parser

def cc_dipole(model, dataloader, dataset_inpath):
    # invert hash table
    inv_folder_table = {v: k for k, v in dataloader.dataset.folder_table.items()}

    dataset_length = len(dataloader.dataset)
    folder_names = [None] * dataset_length
    folder_idxs = np.empty(dataset_length, dtype=np.int64)

    cc_dipole_x = np.empty(dataset_length, dtype=np.float64)
    cc_dipole_y = np.empty(dataset_length, dtype=np.float64)
    cc_dipole_z = np.empty(dataset_length, dtype=np.float64)

    mp2_dipole_x = np.empty(dataset_length, dtype=np.float64)
    mp2_dipole_y = np.empty(dataset_length, dtype=np.float64)
    mp2_dipole_z = np.empty(dataset_length, dtype=np.float64)

    # Loop over all data
    model.eval()
    for idx in tqdm(range(len(dataloader.dataset)), desc="Calculating dipoles", unit=" mol"):
        ## prepare pyscf mf object:
        folder_name = inv_folder_table[idx]
        folder_idx = int(folder_name.split('_')[-1])
        chk = f"{dataset_inpath}/mol_{folder_idx}.chk"
        if not os.path.isfile(chk):
            raise FileNotFoundError(f"chk not found: {chk}")

        # we will load mol and scf reference from chk 
        mf = load_mf(chk)

        ## from chk files, faster:
        with h5py.File(chk, "r") as f:
            t2_mp2 = f["mp2/MP2/t2"][:]
            t2_cc = f["ccsd/t2"][:]
            t1_cc = f["ccsd/t1"][:]

        cc_density = hf_utils.xccsd_density(mf, t1_cc, t2_cc, ao_repr=True)
        mp2_density = hf_utils.xccsd_density(mf, np.zeros_like(t1_cc), t2_mp2, ao_repr=True)
        # this is because if t1=0, then the XCCSD density formula reduces to the MP2 one

        cc_dipole = mf.dip_moment(mf.mol, dm=cc_density, verbose=0)
        mp2_dipole = mf.dip_moment(mf.mol, dm=mp2_density, verbose=0)

        folder_names[idx] = folder_name
        folder_idxs[idx] = folder_idx

        cc_dipole_x[idx], cc_dipole_y[idx], cc_dipole_z[idx] = cc_dipole[0], cc_dipole[1], cc_dipole[2]
        mp2_dipole_x[idx], mp2_dipole_y[idx], mp2_dipole_z[idx] = mp2_dipole[0], mp2_dipole[1], mp2_dipole[2]

    return {
        "idx": folder_idxs,
        "folder_name": folder_names,
        "cc_dipole_x": cc_dipole_x,
        "cc_dipole_y": cc_dipole_y,
        "cc_dipole_z": cc_dipole_z,
        "mp2_dipole_x": mp2_dipole_x,
        "mp2_dipole_y": mp2_dipole_y,
        "mp2_dipole_z": mp2_dipole_z,
    }

def main():
    args = parser_helper().parse_args()

    ckpt_path = args.ckpt_path
    # Safety checks for checkpoint path
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint path '{ckpt_path}' does not exist.")
    if not os.path.isfile(ckpt_path):
        raise ValueError(f"Checkpoint path '{ckpt_path}' is not a file.")

    try:
        model = Trainer.load_from_checkpoint(ckpt_path)
    except Exception as e:
        raise RuntimeError(f"Failed to load model from checkpoint: {e}")

    save_dir = args.save_dir

    print("checkpoint_path", ckpt_path)
    print("save_dir", save_dir)

    dataset_path = args.dataset_path
    dataset_inpath = args.dataset_inpath
    print("dataset_path", dataset_path)
    print("dataset_inpath", dataset_inpath)
    dataloader = initialize_dataloader(
        model,
        dataset_path=dataset_path,
        dataset_inpath=dataset_inpath,
        prep_data=False,
        max_samples=args.max_samples,
        sort_by_folder_number=True,
    )

    dipole_result = cc_dipole(model, dataloader, dataset_inpath)

    # save to csv
    df = pd.DataFrame(dipole_result)
    df.to_csv(os.path.join(save_dir, "dipole_results.csv"))
    print(f"Dipole results saved to {os.path.join(save_dir, 'dipole_results.csv')}")

if __name__ == "__main__":
    main()