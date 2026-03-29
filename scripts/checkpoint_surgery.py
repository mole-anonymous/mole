#!/usr/bin/env python
"""checkpoint_surgery.py

Utility to clone an existing Hydra/Lightning run directory and optionally
modify the learning rate and/or upcast model/optimizer precision to float64.
It updates both the Hydra config (``.hydra/config.yaml``) and the optimizer
state inside the checkpoint (e.g., ``last.ckpt``). The resulting folder can be
passed to ``train.py trainer.resume_dir=...`` so training resumes with the same
optimizer/scheduler state but with your requested changes.

Usage
-----
python checkpoint_surgery.py \
    --run-dir /path/to/old/run \
    --new-lr 1e-4 \
    --precision 64 \
    --out-dir /path/to/new/run   # optional; if omitted, a suffix is added

If ``--out-dir`` is omitted, the new directory name is derived from
``<run-dir>`` with a suffix reflecting requested changes, e.g.:
``<run-dir>_lr1e-4``, ``<run-dir>_fp64``, or ``<run-dir>_lr1e-4_fp64``.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Any, Dict

import torch
import yaml

CKPT_NAME = "last.ckpt"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Clone a Hydra/Lightning run directory and optionally change the "
            "learning rate and/or upcast precision to float64, updating both "
            ".hydra/config.yaml and the checkpoint."
        )
    )
    p.add_argument("--run-dir", required=True, help="Existing run directory produced by train.py")
    p.add_argument("--new-lr", type=float, default=None, help="New learning rate (optional)")
    p.add_argument(
        "--precision",
        type=int,
        choices=[32, 64],
        default=None,
        help=(
            "Upgrade model and optimizer tensors to this precision. Upcasting to "
            "64-bit is supported (32→64). Downgrading is not allowed."
        ),
    )
    p.add_argument(
        "--out-dir",
        default=None,
        help=(
            "Destination directory. If omitted, a new directory is created by "
            "appending a suffix to <run-dir> that reflects requested changes, "
            "e.g., _lr<lr>, _fp64, or _lr<lr>_fp64."
        ),
    )
    p.add_argument(
        "--ckpt-name",
        default=CKPT_NAME,
        help=f"Checkpoint file name inside run directory (default: {CKPT_NAME})",
    )
    return p.parse_args()


def clone_directory(src: Path, dst: Path) -> None:
    if dst.exists():
        raise FileExistsError(f"Destination {dst} already exists")
    print(f"[INFO] Copying {src} → {dst} … (this may take a while)")
    shutil.copytree(src, dst)


def _update_lr_in_config(cfg: Dict[str, Any], new_lr: float) -> None:
    if "trainer" not in cfg:
        cfg["trainer"] = {"base_lr": float(new_lr)}
        print("[INFO] Added trainer section with base_lr", new_lr)
    else:
        old = cfg["trainer"].get("base_lr", "N/A")
        cfg["trainer"]["base_lr"] = float(new_lr)
        print(f"[INFO] trainer.base_lr: {old} → {new_lr}")

def _update_precision_in_config(cfg: Dict[str, Any], new_precision: int) -> None:
    if new_precision != 64:
        raise ValueError("Only upgrading to 64-bit precision is supported.")

    cfg.setdefault("dataset", {})
    if cfg["dataset"].get("dtype", None) == "float64":
        raise ValueError("Config already set to float64 – no precision upgrade needed.")
    cfg["dataset"]["dtype"] = "float64"

    cfg.setdefault("trainer", {})
    old_prec = cfg["trainer"].get("precision", "N/A")
    cfg["trainer"]["precision"] = 64
    print(f"[INFO] trainer.precision: {old_prec} → 64  and dataset.dtype→float64")


def update_config_yaml(hydra_cfg_path: Path, new_lr: float | None, new_precision: int | None) -> None:
    """Load .hydra/config.yaml and apply requested overrides"""
    with hydra_cfg_path.open("r") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    if new_lr is not None:
        _update_lr_in_config(cfg, new_lr)

    if new_precision is not None:
        _update_precision_in_config(cfg, new_precision)

    with hydra_cfg_path.open("w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

def _update_lr_in_ckpt(ckpt: Dict[str, Any], new_lr: float) -> None:
    """Modify optimizer- and scheduler-state dictionaries in-place with new LR."""
    # Update optimizer param groups
    opt_states = ckpt.get("optimizer_states", [])
    if not opt_states:
        print("[WARN] No optimizer state found in checkpoint; skipping LR update")
        return
    for opt_idx, opt_state in enumerate(opt_states):
        for pg in opt_state.get("param_groups", []):
            old_lr = pg.get("lr", None)
            pg["lr"] = float(new_lr)
            print(f"[INFO]  opt[{opt_idx}] lr {old_lr} → {new_lr}")

    # Update scheduler cached lrs if present
    for sch_idx, sch_state in enumerate(ckpt.get("lr_schedulers", [])):
        if "_last_lr" in sch_state:
            sch_state["_last_lr"] = [float(new_lr) for _ in sch_state["_last_lr"]]
        if "base_lrs" in sch_state:
            sch_state["base_lrs"] = [float(new_lr) for _ in sch_state["base_lrs"]]


def _convert_tensor(t: Any, target_dtype: torch.dtype, current_dtype: torch.dtype):
    if isinstance(t, torch.Tensor) and t.dtype == current_dtype:
        return t.to(dtype=target_dtype)
    return t

def upgrade_precision(ckpt: Dict[str, Any], target_prec: int) -> None:
    target_dtype = torch.float64 if target_prec == 64 else torch.float32
    # detect current dtype from first tensor in state_dict
    for v in ckpt["state_dict"].values():
        if isinstance(v, torch.Tensor):
            current_dtype = v.dtype
            break
    else:
        raise RuntimeError("No tensor found in state_dict to infer current precision")

    if current_dtype == target_dtype:
        raise ValueError(
            f"Current precision is already {current_dtype}. No upgrade necessary.")
    if current_dtype == torch.float64 and target_dtype == torch.float32:
        raise ValueError("Downgrading precision is not allowed for safety.")

    print(f"[INFO] Upcasting weights {current_dtype} → {target_dtype}")
    # Convert state_dict
    for k, v in list(ckpt["state_dict"].items()):
        ckpt["state_dict"][k] = _convert_tensor(v, target_dtype, current_dtype)

    # Convert optimizer states tensors if exist
    for opt_state in ckpt.get("optimizer_states", []):
        for state in opt_state.get("state", {}).values():
            for k, v in list(state.items()):
                state[k] = _convert_tensor(v, target_dtype, current_dtype)

    # lr_schedulers may keep last_lr etc as list of tensors
    for sch in ckpt.get("lr_schedulers", []):
        for key, val in list(sch.items()):
            if isinstance(val, list):
                sch[key] = [
                    _convert_tensor(x, target_dtype, current_dtype) if isinstance(x, torch.Tensor) else x
                    for x in val
                ]

def update_checkpoint(ckpt_path: Path, new_lr: float | None, new_precision: int | None) -> None:
    print(f"[INFO] Loading checkpoint {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if new_lr is not None:
        _update_lr_in_ckpt(ckpt, new_lr)

    if new_precision is not None:
        upgrade_precision(ckpt, new_precision)

    torch.save(ckpt, ckpt_path)
    print("[INFO] Checkpoint updated and saved")


def main() -> None:
    args = parse_args()
    src = Path(args.run_dir).expanduser().resolve()
    if not src.is_dir():
        sys.exit(f"Run directory {src} does not exist or is not a directory")

    if args.out_dir is not None:
        dst = Path(args.out_dir).expanduser().resolve()
    else:
        suffix_parts = []
        if args.new_lr is not None:
            # Use general float formatting to keep names compact
            suffix_parts.append(f"lr{args.new_lr:g}")
        if args.precision is not None:
            suffix_parts.append(f"fp{args.precision}")
        suffix = ("_" + "_".join(suffix_parts)) if suffix_parts else "_modified"
        dst = Path(f"{src}{suffix}").resolve()

    clone_directory(src, dst)

    # 1) edit hydra config
    hydra_cfg = dst / ".hydra" / "config.yaml"
    if hydra_cfg.exists():
        update_config_yaml(hydra_cfg, args.new_lr, args.precision)
    else:
        print(f"[WARN] {hydra_cfg} not found. Config not updated.")

    # 2) patch checkpoint
    ckpt_path = dst / args.ckpt_name
    if ckpt_path.exists():
        update_checkpoint(ckpt_path, args.new_lr, args.precision)
    else:
        print(f"[WARN] Checkpoint {ckpt_path} not found — skipping checkpoint patch")

    print(f"[SUCCESS] New run directory ready at {dst}\n")


if __name__ == "__main__":
    main()
