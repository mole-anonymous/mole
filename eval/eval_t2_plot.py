"""
Plot heatmaps of CCSD t2 amplitudes: ground truth vs ML prediction.

Inspired by eval.py: loads a checkpoint, predicts T2 with checkpoint
and compares to ground truth T2 and MP2, then plots heatmaps.

Usage example:
  python eval_t2_plot.py \
    --ckpt_path checkpoints/best_val_model_128.ckpt \
    --dataset_path /path/to/dataset/pt \
    --dataset_inpath /path/to/dataset/chk \
    --sample_idx 0 \
    --save_dir plots
"""

import os
import argparse
from datetime import datetime

import torch
import matplotlib.pyplot as plt
import einops

# Local project imports
from egsmole.trainer.trainer import Trainer
from egsmole.utils.chkfile_utils import load_mf
from egsmole.utils.eval_utils import initialize_dataloader

def plot_t2_panels(
    t2_mp2: torch.Tensor,
    t2_ccsd_gt: torch.Tensor,
    t2_ccsd_pred: torch.Tensor,
    title_suffix="",
    save_path=None,
    show=False,
    clip_quantile: float = 0.995,
):
    """Six-panel visualization focusing on CCSD-MP2 delta prediction.

    Layout (columns = entity, rows = GT vs Pred):
        Col 1: CCSD t2 (GT / Pred)
        Col 2: Delta (CCSD-MP2) (GT / Pred)
        Col 3: MP2 (reference) / Delta Error (Pred-GT)

    Top row (GT):    CCSD GT | Delta GT | MP2
    Bottom row (Pred): CCSD Pred | Delta Pred | Delta Error

    This aligns CCSD and Delta vertical comparisons (GT over Pred) to reduce confusion.

    All inputs are torch 4D tensors [nocc, nocc, nvir, nvir] on the same device.
    """
    assert (
        t2_mp2.shape == t2_ccsd_gt.shape == t2_ccsd_pred.shape
    ), "Shapes must match (mp2, ccsd_gt, ccsd_pred)."

    device = t2_mp2.device

    # Derived tensors (stay on GPU)
    t2_delta_gt = t2_ccsd_gt - t2_mp2
    t2_delta_pred = t2_ccsd_pred - t2_mp2
    t2_delta_err = t2_delta_pred - t2_delta_gt

    # Flatten helper using einops (torch backend)
    def flat(x: torch.Tensor) -> torch.Tensor:
        return einops.rearrange(x, 'i j a b -> (i a) (j b)')

    mp2_2d = flat(t2_mp2)
    ccsd_gt_2d = flat(t2_ccsd_gt)
    delta_gt_2d = flat(t2_delta_gt)
    delta_pred_2d = flat(t2_delta_pred)
    ccsd_pred_2d = flat(t2_ccsd_pred)
    delta_err_2d = flat(t2_delta_err)

    # Amplitude scale shared (MP2, CCSD GT, CCSD Pred)
    amp_vals = torch.cat([mp2_2d.abs().reshape(-1), ccsd_gt_2d.abs().reshape(-1), ccsd_pred_2d.abs().reshape(-1)])
    if clip_quantile <= 0.0 or clip_quantile >= 1.0:
        vmax_amp = float(amp_vals.max()) if amp_vals.numel() else 1.0
    else:
        vmax_amp = float(torch.quantile(amp_vals, torch.tensor(clip_quantile, device=device))) if amp_vals.numel() else 1.0
    if vmax_amp == 0.0:
        vmax_amp = float(amp_vals.max()) if amp_vals.numel() else 1.0
    vmin_amp = -vmax_amp

    # Delta scale
    delta_vals = torch.cat([delta_gt_2d.abs().reshape(-1), delta_pred_2d.abs().reshape(-1)])
    if clip_quantile <= 0.0 or clip_quantile >= 1.0:
        vmax_delta = float(delta_vals.max()) if delta_vals.numel() else 1.0
    else:
        vmax_delta = float(torch.quantile(delta_vals, torch.tensor(clip_quantile, device=device))) if delta_vals.numel() else 1.0
    if vmax_delta == 0.0:
        vmax_delta = float(delta_vals.max()) if delta_vals.numel() else 1.0
    vmin_delta = -vmax_delta

    # Error scale
    err_vals = delta_err_2d.abs().reshape(-1)
    if clip_quantile <= 0.0 or clip_quantile >= 1.0:
        vmax_err = float(err_vals.max()) if err_vals.numel() else 1.0
    else:
        vmax_err = float(torch.quantile(err_vals, torch.tensor(clip_quantile, device=device))) if err_vals.numel() else 1.0
    if vmax_err == 0.0:
        vmax_err = float(err_vals.max()) if err_vals.numel() else 1.0
    vmin_err = -vmax_err

    # Metrics (GPU) then convert
    mae_delta = float(t2_delta_err.abs().mean())
    mae_ccsd = float((t2_ccsd_pred - t2_ccsd_gt).abs().mean())

    # Move flattened arrays to CPU numpy for plotting
    to_np = lambda t: t.detach().cpu().numpy()
    mp2_np = to_np(mp2_2d)
    ccsd_gt_np = to_np(ccsd_gt_2d)
    delta_gt_np = to_np(delta_gt_2d)
    delta_pred_np = to_np(delta_pred_2d)
    ccsd_pred_np = to_np(ccsd_pred_2d)
    delta_err_np = to_np(delta_err_2d)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
    cm = 'seismic'

    fraction = 0.046  # default colorbar fraction
    pad = 0.04       # default colorbar pad
    xlabel = '(j,b) flattened'
    ylabel = '(i,a) flattened'
    
    # temporary hack:
    xlabel = 'Virtual orbitals (b)'
    ylabel = 'Virtual orbitals (a)'

    # Top row (GT)
    im_ccsd_gt = axes[0, 0].imshow(ccsd_gt_np, cmap=cm, vmin=vmin_amp, vmax=vmax_amp, aspect='auto')
    axes[0, 0].set_title('CCSD', fontweight='bold')
    axes[0, 0].set_xlabel(xlabel, fontweight='bold')
    axes[0, 0].set_ylabel(ylabel, fontweight='bold')
    plt.colorbar(im_ccsd_gt, ax=axes[0, 0], fraction=fraction, pad=pad)

    im_ccsd_pred = axes[0, 1].imshow(ccsd_pred_np, cmap=cm, vmin=vmin_amp, vmax=vmax_amp, aspect='auto')
    axes[0, 1].set_title('MoLe', fontweight='bold')
    axes[0, 1].set_xlabel(xlabel, fontweight='bold')
    axes[0, 1].set_ylabel('')
    plt.colorbar(im_ccsd_pred, ax=axes[0, 1], fraction=fraction, pad=pad)

    im_mp2 = axes[0, 2].imshow(mp2_np, cmap=cm, vmin=vmin_amp, vmax=vmax_amp, aspect='auto')
    axes[0, 2].set_title('MP2', fontweight='bold')
    axes[0, 2].set_xlabel(xlabel, fontweight='bold')
    axes[0, 2].set_ylabel('')
    plt.colorbar(im_mp2, ax=axes[0, 2], fraction=fraction, pad=pad)

    # Bottom row (Error)
    im_delta_gt = axes[1, 0].imshow(delta_gt_np, cmap=cm, vmin=vmin_delta, vmax=vmax_delta, aspect='auto')
    axes[1, 0].set_title('CCSD - MP2', fontweight='bold')
    axes[1, 0].set_xlabel(xlabel, fontweight='bold')
    axes[1, 0].set_ylabel(ylabel, fontweight='bold')
    plt.colorbar(im_delta_gt, ax=axes[1, 0], fraction=fraction, pad=pad)

    im_delta_pred = axes[1, 1].imshow(delta_pred_np, cmap=cm, vmin=vmin_delta, vmax=vmax_delta, aspect='auto')
    axes[1, 1].set_title('MoLe - MP2', fontweight='bold')
    axes[1, 1].set_xlabel(xlabel, fontweight='bold')
    axes[1, 1].set_ylabel('')
    plt.colorbar(im_delta_pred, ax=axes[1, 1], fraction=fraction, pad=pad)

    im_delta_err = axes[1, 2].imshow(delta_err_np, cmap=cm, vmin=vmin_err, vmax=vmax_err, aspect='auto')
    axes[1, 2].set_title('MoLe - CCSD', fontweight='bold')
    axes[1, 2].set_xlabel(xlabel, fontweight='bold')
    axes[1, 2].set_ylabel('')
    plt.colorbar(im_delta_err, ax=axes[1, 2], fraction=fraction, pad=pad)

    fig.suptitle(
        (
            f"t2 Panels {title_suffix} | Vertical: GT vs Pred | "
            f"MAE(CCSD)={mae_ccsd:.2e} MAE(Delta)={mae_delta:.2e}"
        ),
        fontsize=14,
    )

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=500)
    if show:
        plt.show()
    plt.close(fig)

    return {
        'mae_delta': mae_delta,
        'mae_ccsd': mae_ccsd,
        'vmax_amp': vmax_amp,
        'vmax_delta': vmax_delta,
        'vmax_err': vmax_err,
    }


def reordering_by_magnitude(
    t2_ccsd_gt_vis: torch.Tensor,
    t2_pred_vis: torch.Tensor,
    t2_mp2_vis: torch.Tensor,
    ) -> torch.Tensor:
    """Reorder three t2 amplitude tensors for improved visualization.

    Reorders occupied/virtual indices by descending importance computed from the
    ground-truth CCSD amplitudes.

    Inputs:
        t2_ccsd_gt_vis (torch.Tensor): Ground-truth CCSD t2 amplitudes of shape
            (nocc, nocc, nvir, nvir).
        t2_pred_vis (torch.Tensor): Predicted CCSD t2 amplitudes (same shape).
        t2_mp2_vis (torch.Tensor): MP2 reference t2 amplitudes (same shape).

    Behavior:
        - Flattens tensors to 2D using einops: 'i j a b -> (i a) (j b)'.
        - Computes per-index importance from the absolute row/column sums of the
          flattened ground-truth matrix, combines them, and sorts indices by
          descending importance.
        - Applies the same permutation to rows and columns of all three flattened
          matrices and reshapes them back to (nocc, nocc, nvir, nvir).

    Returns:
        tuple(torch.Tensor, torch.Tensor, torch.Tensor): Reordered
        (t2_ccsd_gt_vis, t2_pred_vis, t2_mp2_vis).
    """
    occ_limit, _, nvir, _ = t2_ccsd_gt_vis.shape
    # Use the ground truth to determine ordering
    t2_gt_flat = einops.rearrange(t2_ccsd_gt_vis, 'i j a b -> (i a) (j b)')
    
    # Compute combined importance (row + column norms)
    row_norms = t2_gt_flat.abs().sum(dim=1)
    col_norms = t2_gt_flat.abs().sum(dim=0)
    combined_importance = (row_norms + col_norms) / 2

    # Sort indices by descending importance
    _, perm_tensor = torch.sort(combined_importance, descending=True)

    t2_mp2_vis_flat = einops.rearrange(t2_mp2_vis, 'i j a b -> (i a) (j b)')
    t2_pred_vis_flat = einops.rearrange(t2_pred_vis, 'i j a b -> (i a) (j b)')

    t2_mp2_vis = t2_mp2_vis_flat[perm_tensor, :][:, perm_tensor]
    t2_ccsd_gt_vis = t2_gt_flat[perm_tensor, :][:, perm_tensor]
    t2_pred_vis = t2_pred_vis_flat[perm_tensor, :][:, perm_tensor]
    
    t2_mp2_vis = einops.rearrange(t2_mp2_vis, '(i a) (j b) -> i j a b', i=occ_limit, a=nvir, j=occ_limit, b=nvir)
    t2_ccsd_gt_vis = einops.rearrange(t2_ccsd_gt_vis, '(i a) (j b) -> i j a b', i=occ_limit, a=nvir, j=occ_limit, b=nvir)
    t2_pred_vis = einops.rearrange(t2_pred_vis, '(i a) (j b) -> i j a b', i=occ_limit, a=nvir, j=occ_limit, b=nvir)
    return t2_ccsd_gt_vis, t2_pred_vis, t2_mp2_vis



def main():
    parser = argparse.ArgumentParser(description="Plot heatmaps for t2 amplitudes: GT vs ML prediction")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to Lightning checkpoint (.ckpt)")
    parser.add_argument("--dataset_path", type=str, default="None", help="Dataset path for .pt files (optional override)")
    parser.add_argument("--dataset_inpath", type=str, default="None", help="Dataset path for .chk files (optional override)")
    parser.add_argument("--prep_data", action="store_true", default=False, help="Run dataprep before loading dataset")
    parser.add_argument("--sample_idx", type=int, default=0, help="Index within dataloader to visualize")
    parser.add_argument("--save_dir", type=str, default="plots", help="Directory to save the heatmap PNG")
    parser.add_argument("--show", action="store_true", help="Display the plot interactively")
    parser.add_argument("--occ_limit", type=int, default=2, help="Number of occupied orbitals to display (truncate)")
    parser.add_argument("--reorder", action="store_true", help="Reorder orbitals for better visualization")
    args = parser.parse_args()

    ckpt_path = args.ckpt_path
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Load model
    model = Trainer.load_from_checkpoint(ckpt_path)
    model.eval()

    # Build dataloader with optional overrides
    dataloader = initialize_dataloader(
        model,
        dataset_path=args.dataset_path,
        dataset_inpath=args.dataset_inpath,
        prep_data=args.prep_data,
    )

    # Resolve sample index and corresponding chk path via folder_table mapping
    inv_folder_table = {v: k for k, v in dataloader.dataset.folder_table.items()}
    total = len(dataloader.dataset)
    if args.sample_idx < 0 or args.sample_idx >= total:
        raise IndexError(f"sample_idx {args.sample_idx} out of range [0, {total-1}]")

    # Fetch a single sample directly from the Dataset, then add batch dimension
    ds = dataloader.dataset
    raw_sample = ds[args.sample_idx]
    target_sample = {}
    for k, v in raw_sample.items():
        if torch.is_tensor(v):
            target_sample[k] = v.unsqueeze(0)
        else:
            target_sample[k] = v

    # Build chk filename
    folder_name = inv_folder_table[args.sample_idx]
    folder_idx = int(folder_name.split('_')[-1])
    dataset_inpath = dataloader.dataset.dataset_inpath
    chk = f"{dataset_inpath}/mol_{folder_idx}.chk"
    if not os.path.isfile(chk):
        raise FileNotFoundError(f"chk not found: {chk}")

    # Move sample to device and run prediction
    target_sample = {k: v.to(model.device) for k, v in target_sample.items()}
    model.process_batch(target_sample)
    with torch.no_grad():
        t1_pred, t2_pred = model.predict_step(target_sample, batch_idx=args.sample_idx)

    # Ground truth localized tensors
    t1_gt = target_sample["t1_ccsd"]
    t2_ccsd_gt = target_sample["t2_ccsd"]
    t2_mp2 = target_sample["t2_mp2"]

    # Reconstruct canonical full tensors
    # mol = mf.mol
    # t1_pred_can, t2_pred_can = reconstruct_canonical_from_local_predictions(mol, chk, t1_pred, t2_pred)
    # t1_gt_can, t2_gt_can = reconstruct_canonical_from_local_predictions(mol, chk, t1_gt_loc, t2_gt_loc)
    ### ^ this reintroduces core, makes nocc counting confusing for visualization

    # remove batch dimension
    t1_pred = t1_pred.squeeze(0)
    t2_pred = t2_pred.squeeze(0)
    t1_gt = t1_gt.squeeze(0)
    t2_ccsd_gt = t2_ccsd_gt.squeeze(0)
    t2_mp2 = t2_mp2.squeeze(0)

    # Sanity-check shapes to SCF occupied/virtual partition
    nocc = t1_pred.shape[0]
    nvir = t1_pred.shape[1]
    assert t1_pred.shape == (nocc, nvir)
    assert t1_gt.shape == (nocc, nvir)
    assert t2_pred.shape == (nocc, nocc, nvir, nvir)
    assert t2_ccsd_gt.shape == (nocc, nocc, nvir, nvir)
    assert t2_mp2.shape == (nocc, nocc, nvir, nvir)

    # Truncate occupied orbitals for visualization
    occ_limit = args.occ_limit
    if occ_limit <= 0 or occ_limit > nocc:
        occ_limit = nocc  # fallback
    t2_pred_vis = t2_pred[:occ_limit, :occ_limit]
    t2_ccsd_gt_vis = t2_ccsd_gt[:occ_limit, :occ_limit]
    t2_mp2_vis = t2_mp2[:occ_limit, :occ_limit]

    # reorder matrix to maximize visibility:
    if args.reorder:
        t2_ccsd_gt_vis, t2_pred_vis, t2_mp2_vis = reordering_by_magnitude(
            t2_ccsd_gt_vis,
            t2_pred_vis,
            t2_mp2_vis,
        )

    # Prepare save path
    ts = datetime.now().strftime("%Y%m%d%H%M%S")
    os.makedirs(args.save_dir, exist_ok=True)
    out_png = os.path.join(
        args.save_dir,
        f"t2_heatmap_idx{args.sample_idx}_nocc{nocc}_nvir{nvir}_{ts}.png",
    )

    title_suffix = f"(idx={args.sample_idx}, nocc={nocc}, nvir={nvir})"
    metrics = plot_t2_panels(
        t2_mp2_vis,
        t2_ccsd_gt_vis,
        t2_pred_vis,
        title_suffix,
        save_path=out_png,
        show=args.show,
        clip_quantile=0.99,
        # clip_quantile=1.0,
    )

    # Also print a quick summary metric
    print(f"Saved panels to: {out_png}")
    print(f"MAE(CCSD)={metrics['mae_ccsd']:.6e} MAE(Delta)={metrics['mae_delta']:.6e}")


if __name__ == "__main__":
    main()

