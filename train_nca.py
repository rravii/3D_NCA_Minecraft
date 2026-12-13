"""Train a 3D Artefacts NCA from scratch on any NBT target.

Use it from a notebook (see notebooks/Train_NCA_From_Scratch.ipynb):

    import train_nca
    result = train_nca.run_training("village/Extra_dark_oak.nbt", epochs=20000)

or from a terminal:

    python train_nca.py --nbt village/Extra_dark_oak.nbt --epochs 20000
    python train_nca.py --nbt fortress/fortress_wall_gate.nbt --set num_hidden_channels=10
    python train_nca.py --list            # show all NBT targets in the dataset

Train it to regrow after damage (cuts a sphere out of 2 samples per batch):

    python train_nca.py --nbt fortress/fortress_wall_gate.nbt --set damage=true
    python train_nca.py --nbt fortress/fortress_wall_gate.nbt --set damage=true --epochs 5000 \
        --pretrained trained_models/2026-12-11_fortress_wall_gate/fortress_wall_gate_From_Scratch.pt

`--nbt` accepts an absolute path, a path relative to the dataset's nbts folder,
or a bare file name (it is searched for in the nbts folder).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import torch
import yaml
from einops import rearrange

REPO_ROOT = Path(__file__).resolve().parent
NBT_ROOT = REPO_ROOT / "artefact_nca" / "data" / "structs_dataset" / "nbts"
DEFAULT_BASE_CONFIG = REPO_ROOT / "pretrained_models" / "Extra_dark_oak" / "extra_dark_oak.yaml"
CHECKPOINT_ROOT = REPO_ROOT / "checkpoints"
OUTPUT_ROOT = REPO_ROOT / "nca_outputs"
# Short test runs (smoke tests) go into sub-folders so they don't mix with real runs.
SMOKE_CHECKPOINT_ROOT = CHECKPOINT_ROOT / "smoke_tests"
SMOKE_OUTPUT_ROOT = OUTPUT_ROOT / "smoke_tests"
# Trainers built only to preview a target or evaluate a checkpoint still create a run
# folder; it is put here and removed again right away.
SCRATCH_ROOT = CHECKPOINT_ROOT / "_scratch"


def remove_empty_run_dir(path) -> bool:
    """Delete a run folder that holds no checkpoint and only empty TensorBoard files.

    The base trainer creates a run folder when it is constructed and another one when
    train() starts, so every run leaves one empty folder behind; this removes it.
    """
    p = Path(str(path)).resolve()
    if not p.is_dir() or CHECKPOINT_ROOT.resolve() not in p.parents:
        return False
    files = [f for f in p.rglob("*") if f.is_file()]
    if any(f.suffix == ".pt" or "tfevents" not in f.name or f.stat().st_size > 1024 for f in files):
        return False
    import shutil
    shutil.rmtree(p)
    parent = p.parent
    if parent.resolve() == SCRATCH_ROOT.resolve() and not any(parent.iterdir()):
        parent.rmdir()
    return True

# Training recipe validated on Extra Dark Oak (see README notes / experiment log):
# stable optimisation (lr 1e-3, init std 0.05, gradient clipping in the trainer),
# rollouts matching inference length, and a loss that penalises over-growth.
DEFAULT_RECIPE: Dict[str, Any] = {
    "use_bce_loss": False,
    "use_sample_pool": True,
    "min_steps": 48,
    "max_steps": 65,  # randint upper bound is exclusive -> 48..64 updates
    "use_rollout_curriculum": False,
    "soft_iou_weight": 0.5,
    "air_loss_dilation": 5,
    "num_seed_resets": 2,
    "early_stoppage": False,
    "visualize_output": False,
    "model_config": {"normal_std": 0.05},
    "optimizer_config": {"lr": 0.001},
}


# Learning rate when fine-tuning a trained model (--pretrained); about where the 20,000
# iteration schedule of a from-scratch run ends (0.001 * 0.9999**20000 = 0.000135).
FINETUNE_LR = 1e-4


# ----------------------------------------------------------------------------
# Target discovery
# ----------------------------------------------------------------------------
def list_targets(root: Path = NBT_ROOT) -> List[str]:
    """All NBT files in the dataset, relative to the nbts folder."""
    return sorted(str(p.relative_to(root)) for p in root.rglob("*.nbt"))


def resolve_nbt(nbt: str | os.PathLike) -> Path:
    """Accept an absolute path, a path relative to the nbts folder or a bare file name."""
    p = Path(nbt).expanduser()
    candidates = [p, REPO_ROOT / p, NBT_ROOT / p]
    if p.suffix != ".nbt":
        candidates += [c.with_suffix(".nbt") for c in candidates]
    for c in candidates:
        if c.is_file():
            return c.resolve()
    name = p.name if p.suffix == ".nbt" else p.name + ".nbt"
    matches = sorted(NBT_ROOT.rglob(name))
    if len(matches) == 1:
        return matches[0].resolve()
    if len(matches) > 1:
        raise ValueError(
            "'{}' matches several files, give the folder too:\n  {}".format(
                nbt, "\n  ".join(str(m.relative_to(NBT_ROOT)) for m in matches)
            )
        )
    raise FileNotFoundError(
        "NBT target '{}' not found. Use list_targets() / --list to see what exists.".format(nbt)
    )


def default_run_name(nbt_path: Path, finetune: bool = False, damage: bool = False) -> str:
    return "{}{}_{}".format(nbt_path.stem, "_Damage" if damage else "", "Finetune" if finetune else "From_Scratch")


# ----------------------------------------------------------------------------
# Trainer construction
# ----------------------------------------------------------------------------
def deep_merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_trainer(
    nbt: str | os.PathLike,
    name: Optional[str] = None,
    overrides: Optional[Dict[str, Any]] = None,
    base_config: str | os.PathLike = DEFAULT_BASE_CONFIG,
    seed: int = 42,
    device_id: int = 0,
    checkpoint_root: str | os.PathLike = CHECKPOINT_ROOT,
    pretrained_path: Optional[str] = None,
):
    """Create a VoxelCATrainer for `nbt`.

    With pretrained_path, the model starts from those weights (fine-tuning) with a fresh
    optimizer at FINETUNE_LR, unless overrides set optimizer_config.lr. The original code
    restored the old optimizer state instead. A fresh optimizer at the from-scratch rate
    (0.001) is worse: Adam's first steps move every weight by about the learning rate,
    which dropped the fortress model from IoU 0.97 to 0.48 in one iteration.
    """
    from artefact_nca.trainer.voxel_ca_trainer import VoxelCATrainer

    nbt_path = resolve_nbt(nbt)
    config = deep_merge(DEFAULT_RECIPE, overrides or {})
    if pretrained_path and "lr" not in (overrides or {}).get("optimizer_config", {}):
        config["optimizer_config"]["lr"] = FINETUNE_LR
    name = name or default_run_name(nbt_path, finetune=bool(pretrained_path), damage=bool(config.get("damage")))
    use_cuda = torch.cuda.is_available()
    config = deep_merge(
        config,
        {
            "name": name,
            "pretrained_path": None,
            "use_cuda": use_cuda,
            "device_id": device_id,
            "dataset_config": {"nbt_path": str(nbt_path)},
            "logging_config": {"checkpoint_path": str(Path(checkpoint_root).resolve())},
        },
    )
    set_random_seed(seed)
    trainer = VoxelCATrainer.from_config(config_path=str(base_config), config=config)
    trainer.nbt_path = nbt_path
    if pretrained_path:
        pt = Path(pretrained_path).expanduser().resolve()
        trainer.load_model(str(pt), load_optimizer_and_scheduler=False)
        trainer.pretrained_path = str(pt)
        trainer.config["trainer"]["pretrained_path"] = str(pt)  # recorded in the saved YAML
    return trainer


def _nbt_from_config(nbt_path: str) -> Path:
    """nbt_path from a saved YAML, which may be absolute and from another machine."""
    marker = "structs_dataset/nbts/"
    p = str(nbt_path).replace("\\", "/")
    if marker in p and not Path(p).is_file():
        p = p.split(marker, 1)[1]
    return resolve_nbt(p)


def load_checkpoint(checkpoint: str | os.PathLike, device_id: int = 0):
    """Rebuild a trainer from a saved checkpoint (.pt) using the YAML saved next to it.

    Works for checkpoints written by this script, by the notebooks and for the authors'
    pretrained models. Nothing is written into the checkpoint folder.
    """
    from artefact_nca.trainer.voxel_ca_trainer import VoxelCATrainer
    from artefact_nca.config import load_config

    pt = Path(checkpoint).expanduser().resolve()
    yamls = sorted(pt.parent.glob("*.yaml"))
    if not yamls:
        raise FileNotFoundError("No config YAML next to {}".format(pt))
    saved = load_config(str(yamls[0]), config_name=VoxelCATrainer._config_name_)
    nbt_path = _nbt_from_config(saved.trainer.dataset_config.nbt_path)
    trainer = VoxelCATrainer.from_config(
        config_path=str(yamls[0]),
        config={
            "use_cuda": torch.cuda.is_available(),
            "device_id": device_id,
            "pretrained_path": None,
            "dataset_config": {"nbt_path": str(nbt_path)},
            "logging_config": {"checkpoint_path": str(SCRATCH_ROOT)},
        },
    )
    # Checkpoints also hold the optimizer config (OmegaConf objects), which the
    # weights-only loader refuses. Only load checkpoints you trust.
    state = torch.load(str(pt), map_location=trainer.device, weights_only=False)
    trainer.model.load_state_dict(state["model"] if "model" in state else state)
    trainer.nbt_path = nbt_path
    remove_empty_run_dir(trainer.base_checkpoint_path)
    return trainer


def describe(trainer) -> str:
    t = trainer
    target = np.asarray(t.dataset.target_voxel)
    lines = [
        "Run name:            {}".format(t.name),
        "Target NBT:          {}".format(getattr(t, "nbt_path", "?")),
        "Target grid:         {} ({} occupied voxels)".format(target.shape, int((target > 0).sum())),
        "Block categories:    {} (incl. air)".format(t.num_categories),
        "Hidden channels:     {}".format(t.num_hidden_channels),
        "Update net dims:     {}".format(list(t.model.update_net_channel_dims)),
        "Device:              {}".format(next(t.model.parameters()).device),
        "Pretrained weights:  {}".format(t.pretrained_path),
        "Learning rate:       {}".format(t.optimizer.param_groups[0]["lr"]),
        "Rollout steps:       {}..{}".format(t.min_steps, t.max_steps - 1),
        "soft_iou_weight:     {}".format(t.soft_iou_weight),
        "air_loss_dilation:   {}".format(t.air_loss_dilation),
        "num_seed_resets:     {}".format(t.num_seed_resets),
        "Damage training:     {}".format(
            "{} samples per batch, radius {}".format(t.num_damaged, t.damage_radius()) if t.damage else "off"),
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# Evaluation and rendering
# ----------------------------------------------------------------------------
@torch.no_grad()
def evaluate(trainer, steps: Iterable[int] = (48, 64, 100), n_seeds: int = 8, seed: int = 0):
    """Grow `n_seeds` structures from the seed and score them against the target.

    iou        occupancy IoU (block vs air), 1.0 = perfect shape
    class_acc  fraction of target voxels predicted with the correct block type
    fill_ratio predicted occupied voxels / target occupied voxels (1.0 ideal; >1 over-growth)
    dead       number of seeds whose growth died out (IoU < 0.05)
    """
    t = trainer
    t.model.eval()
    set_random_seed(seed)
    K = t.num_categories
    target = t.dataset.targets[0]
    occ_t = (target > 0)[None]
    x = torch.from_numpy(t.get_seed(n_seeds)).float().to(t.device)
    done, results = 0, {}
    for s in sorted(steps):
        x = t.model(x, steps=s - done)
        done = s
        cls = rearrange(x, "b d h w c -> b c d h w")[:, :K].argmax(1)
        occ_p = cls > 0
        iou = (occ_p & occ_t).sum((1, 2, 3)).float() / (occ_p | occ_t).sum((1, 2, 3)).float()
        fg = occ_t.expand_as(occ_p)
        acc = ((cls == target[None]) & fg).sum((1, 2, 3)).float() / fg.sum((1, 2, 3)).float()
        results[int(s)] = {
            "iou": round(iou.mean().item(), 4),
            "iou_std": round(iou.std().item(), 4),
            "class_acc": round(acc.mean().item(), 4),
            "fill_ratio": round((occ_p.sum((1, 2, 3)).float().mean() / occ_t.sum()).item(), 3),
            "dead": int((iou < 0.05).sum().item()),
            "per_seed_iou": [round(v, 3) for v in iou.tolist()],
        }
    return results


@torch.no_grad()
def evaluate_damage(trainer, grow_steps: int = 64, regrow_steps: int = 64, n_seeds: int = 8,
                    radius: Optional[int] = None, seed: int = 0):
    """Damage test: grow, cut a sphere out of the structure, let it regrow, score each stage.

    The cut is centred on a random block of the target and has the radius used in damage
    training (grid size // damage_radius_denominator, 6 blocks for a 30^3 grid).
    Returns IoU (and right block type) before the cut, right after it and after regrowth.
    """
    t = trainer
    t.model.eval()
    set_random_seed(seed)
    K = t.num_categories
    target = t.dataset.targets[0]
    occ_t = (target > 0)[None]
    r = radius or t.damage_radius()

    def scores(x):
        cls = rearrange(x, "b d h w c -> b c d h w")[:, :K].argmax(1)
        occ_p = cls > 0
        iou = (occ_p & occ_t).sum((1, 2, 3)).float() / (occ_p | occ_t).sum((1, 2, 3)).float()
        fg = occ_t.expand_as(occ_p)
        acc = ((cls == target[None]) & fg).sum((1, 2, 3)).float() / fg.sum((1, 2, 3)).float()
        return round(iou.mean().item(), 4), round(acc.mean().item(), 4)

    x = t.model(torch.from_numpy(t.get_seed(n_seeds)).float().to(t.device), steps=grow_steps)
    before = scores(x)
    for i in range(n_seeds):
        t.damage_cells(x[i], t.random_damage_centre(), r)
    damaged = scores(x)
    x = t.model(x, steps=regrow_steps)
    after = scores(x)
    return {
        "radius": r, "grow_steps": grow_steps, "regrow_steps": regrow_steps,
        "iou_before": before[0], "iou_damaged": damaged[0], "iou_after": after[0],
        "class_acc_before": before[1], "class_acc_after": after[1],
        # share of the IoU lost by the cut that came back (1 = full recovery)
        "recovered": round((after[0] - damaged[0]) / max(before[0] - damaged[0], 1e-6), 3),
    }


def format_damage(d) -> str:
    return ("  damage test (radius {radius}): IoU {iou_before:.3f} -> {iou_damaged:.3f} after the cut "
            "-> {iou_after:.3f} after {regrow_steps} more steps ({pct:.0f}% of the loss recovered)").format(
        pct=100 * d["recovered"], **d)


def format_eval(results) -> str:
    return "\n".join(
        "  {:>4} steps: IoU {:.3f} ±{:.3f} | class acc {:.3f} | fill {:.2f}x | dead {}/{}".format(
            s, r["iou"], r["iou_std"], r["class_acc"], r["fill_ratio"], r["dead"], len(r["per_seed_iou"])
        )
        for s, r in results.items()
    )


@torch.no_grad()
def render_comparison(trainer, out_png=None, steps: int = 64, seed: int = 42, title: str = ""):
    """Target next to one grown structure. Returns the matplotlib figure."""
    import matplotlib.pyplot as plt
    from artefact_nca.utils.voxel_utils import replace_colors

    t = trainer
    t.model.eval()
    set_random_seed(seed)
    x = t.model(torch.from_numpy(t.get_seed(1)).float().to(t.device), steps=steps)
    pred = rearrange(x.cpu().numpy(), "b d h w c -> b w d h c")[..., : t.num_categories].argmax(-1)
    pred = replace_colors(pred, t.dataset.target_color_dict)[0]
    tgt = rearrange(t.dataset.targets[:1].cpu().numpy(), "b d h w -> b w d h")
    tgt = replace_colors(tgt, t.dataset.target_color_dict)[0]

    fig = plt.figure(figsize=(14, 7))
    panels = [(tgt, "Target"), (pred, "{} NCA, {} updates".format(title, steps).strip())]
    for i, (grid, label) in enumerate(panels):
        grid = grid.copy()
        grid[grid == "_empty"] = None
        ax = fig.add_axes([i * 0.5, 0.0, 0.5, 0.92], projection="3d")
        ax.voxels(grid, facecolors=grid, edgecolor="k", linewidth=0.1)
        ax.set_axis_off()
        fig.text(i * 0.5 + 0.25, 0.95, label, ha="center", va="center", fontsize=14)
    if out_png is not None:
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=90, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------------
def run_training(
    nbt: str | os.PathLike,
    name: Optional[str] = None,
    epochs: int = 20000,
    batch_size: int = 5,
    checkpoint_interval: int = 100,
    overrides: Optional[Dict[str, Any]] = None,
    base_config: str | os.PathLike = DEFAULT_BASE_CONFIG,
    seed: int = 42,
    device_id: int = 0,
    pretrained_path: Optional[str] = None,
    render_steps: int = 64,
    checkpoint_root: str | os.PathLike = CHECKPOINT_ROOT,
    output_root: str | os.PathLike = OUTPUT_ROOT,
) -> Dict[str, Any]:
    """Build, train, save, evaluate and render. Returns paths and metrics."""
    trainer = build_trainer(
        nbt, name=name, overrides=overrides, base_config=base_config, seed=seed,
        device_id=device_id, pretrained_path=pretrained_path, checkpoint_root=checkpoint_root,
    )
    print(describe(trainer), flush=True)
    setup_dir = trainer.base_checkpoint_path  # empty folder made at construction
    metrics = trainer.train(epochs=epochs, batch_size=batch_size, checkpoint_interval=checkpoint_interval)
    final_dir = trainer.save(path_name="final")
    run_dir = Path(trainer.base_checkpoint_path)
    if Path(setup_dir).resolve() != run_dir.resolve():
        remove_empty_run_dir(setup_dir)

    results = evaluate(trainer, steps=sorted({48, render_steps, 100}))
    damage_test = evaluate_damage(trainer, grow_steps=render_steps)
    out_dir = Path(output_root) / run_dir.name.rstrip("/")
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / "{}_comparison.png".format(trainer.name)
    render_comparison(trainer, png, steps=render_steps, title=trainer.name)
    summary = {
        "name": trainer.name,
        "nbt": str(trainer.nbt_path),
        "epochs": epochs,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "last_train_metrics": {k: float(v) for k, v in metrics.items()},
        "checkpoint_dir": str(run_dir),
        "final_checkpoint": str(final_dir),
        "eval": results,
        "damage_test": damage_test,
        "comparison_png": str(png),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("Final checkpoint:", final_dir)
    print("Evaluation (8 seeds):\n" + format_eval(results) + "\n" + format_damage(damage_test))
    print("Comparison image:", png, flush=True)
    return summary


def _parse_set(items: List[str]) -> Dict[str, Any]:
    """--set a.b=1 -> {"a": {"b": 1}} (values parsed as YAML)."""
    out: Dict[str, Any] = {}
    for item in items or []:
        key, _, value = item.partition("=")
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(value)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nbt", action="append", help="NBT target (repeat to train several, one after another)")
    ap.add_argument("--name", help="run name (only with a single --nbt)")
    ap.add_argument("--epochs", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=5)
    ap.add_argument("--checkpoint-interval", type=int, default=100)
    ap.add_argument("--config", default=str(DEFAULT_BASE_CONFIG), help="base YAML config")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. num_hidden_channels=10 model_config.update_net_channel_dims=[32,32]")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--pretrained", help="checkpoint .pt to fine-tune from (fresh optimizer and learning rate)")
    ap.add_argument("--list", action="store_true", help="list available NBT targets and exit")
    args = ap.parse_args()

    if args.list:
        print("\n".join(list_targets()))
        return
    if not args.nbt:
        ap.error("give --nbt (or --list)")
    if args.name and len(args.nbt) > 1:
        ap.error("--name only works with a single --nbt")

    import matplotlib
    matplotlib.use("Agg")
    os.chdir(REPO_ROOT)
    for nbt in args.nbt:
        run_training(
            nbt, name=args.name, epochs=args.epochs, batch_size=args.batch_size,
            checkpoint_interval=args.checkpoint_interval, overrides=_parse_set(args.set),
            base_config=args.config, seed=args.seed, device_id=args.device_id,
            pretrained_path=args.pretrained,
        )


if __name__ == "__main__":
    main()
