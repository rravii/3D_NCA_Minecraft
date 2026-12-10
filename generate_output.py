from __future__ import print_function

import os
import random
import re
import shutil
from pathlib import Path

import numpy as np
import torch
import matplotlib

# Headless rendering for the remote Kubernetes cluster.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from einops import rearrange

from artefact_nca.trainer.voxel_ca_trainer import VoxelCATrainer
from artefact_nca.utils.minecraft.voxel_utils import replace_colors


# ============================================================
# CONFIGURATION
# ============================================================

# Use the same rollout length when comparing checkpoints.
STEPS = 64
DEVICE_ID = 0
FPS = 12
VIDEO_FRAME_STRIDE = 8
INFERENCE_SEED = int(os.environ.get("NCA_SEED", "42"))

# Absolute paths avoid depending on the terminal's current directory.
PROJECT_ROOT = Path("/storage/3d-artefacts-nca")
CONFIG_PATH = PROJECT_ROOT / "pretrained_models/Extra_dark_oak/extra_dark_oak.yaml"
NBT_PATH = (
    PROJECT_ROOT
    / "artefact_nca/data/structs_dataset/nbts/village/Extra_dark_oak.nbt"
)

CHECKPOINTS_ROOT = PROJECT_ROOT / "checkpoints"
scratch_runs = sorted(
    path
    for path in CHECKPOINTS_ROOT.glob("*_Extra_Dark_Oak_Soft_Finetune")
    if any((path / "checkpoints").rglob("*.pt"))
)
if not scratch_runs:
    raise FileNotFoundError(
        "No Extra_Dark_Oak_Soft_Finetune runs found under: {}".format(CHECKPOINTS_ROOT)
    )
SCRATCH_RUN_DIR = scratch_runs[-1]
CHECKPOINT_DIR = SCRATCH_RUN_DIR / "checkpoints"

print("---------------------------------------------------------------")
print("CHECKPOINT_DIR:", CHECKPOINT_DIR)

# ============================================================
# 1. VALIDATE PATHS AND FIND THE LATEST SCRATCH CHECKPOINT
# ============================================================

if not CONFIG_PATH.is_file():
    raise FileNotFoundError("Config file not found: {}".format(CONFIG_PATH))

if not NBT_PATH.is_file():
    raise FileNotFoundError("NBT target file not found: {}".format(NBT_PATH))

checkpoint_candidates = list(CHECKPOINT_DIR.rglob("*.pt"))
if not checkpoint_candidates:
    raise FileNotFoundError(
        "No .pt checkpoint files found under: {}".format(CHECKPOINT_DIR)
    )


def checkpoint_iteration(path):
    """Return the iteration number from a repository checkpoint filename."""
    match = re.search(r"iteration_(\d+)\.pt$", path.name)
    return int(match.group(1)) if match else -1


# Prefer the explicitly saved final checkpoint, then the greatest numbered
# iteration. If neither exists, fall back to modification time.
final_checkpoints = [p for p in checkpoint_candidates if p.parent.name == "final"]
numbered_checkpoints = [p for p in checkpoint_candidates if checkpoint_iteration(p) >= 0]
checkpoint_override = os.environ.get("NCA_CHECKPOINT")
if checkpoint_override:
    CHECKPOINT_PATH = Path(checkpoint_override).expanduser().resolve()
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            "Selected checkpoint does not exist: {}".format(CHECKPOINT_PATH)
        )
elif final_checkpoints:
    CHECKPOINT_PATH = max(final_checkpoints, key=lambda p: p.stat().st_mtime)
elif numbered_checkpoints:
    CHECKPOINT_PATH = max(numbered_checkpoints, key=checkpoint_iteration)
else:
    CHECKPOINT_PATH = max(checkpoint_candidates, key=lambda p: p.stat().st_mtime)

if "Extra_Dark_Oak_Soft_Finetune" not in str(CHECKPOINT_PATH):
    raise RuntimeError(
        "The selected checkpoint does not look like the expected scratch run:\n{}\n"
        "Check SCRATCH_RUN_DIR before continuing.".format(CHECKPOINT_PATH)
    )

OUTPUT_DIR = (
    PROJECT_ROOT
    / "nca_outputs/extra_dark_oak_Soft_Finetune"
    / CHECKPOINT_PATH.parent.name
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("Configuration:")
print("Project:", PROJECT_ROOT)
print("YAML config:", CONFIG_PATH)
print("NBT target:", NBT_PATH)
print("Scratch checkpoint:", CHECKPOINT_PATH)
checkpoint_step = checkpoint_iteration(CHECKPOINT_PATH)
print("Checkpoint iteration:", "final" if checkpoint_step < 0 else checkpoint_step)
CHECKPOINT_CONFIG_PATH = CHECKPOINT_PATH.parent / "Extra_Dark_Oak_Soft_Finetune.yaml"
if not CHECKPOINT_CONFIG_PATH.is_file():
    raise FileNotFoundError(
        "Training config for selected checkpoint not found: {}".format(
            CHECKPOINT_CONFIG_PATH
        )
    )
print("Checkpoint config:", CHECKPOINT_CONFIG_PATH)
print("Output directory:", OUTPUT_DIR)
print("=" * 65)


# ============================================================
# 2. CHECK CUDA
# ============================================================

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available inside this Kubernetes pod. "
        "Check GPU allocation and the CUDA-enabled PyTorch installation."
    )

if DEVICE_ID >= torch.cuda.device_count():
    raise RuntimeError(
        "Requested CUDA device {} but only {} CUDA device(s) are visible.".format(
            DEVICE_ID, torch.cuda.device_count()
        )
    )

torch.cuda.set_device(DEVICE_ID)
print("GPU:", torch.cuda.get_device_name(DEVICE_ID))
print("PyTorch:", torch.__version__)
print("PyTorch CUDA runtime:", torch.version.cuda)


# ============================================================
# 3. LOAD THE MODEL FROM YOUR SCRATCH-TRAINED CHECKPOINT
# ============================================================

print("\nLoading your scratch-trained Extra Dark Oak checkpoint...")

random.seed(INFERENCE_SEED)
np.random.seed(INFERENCE_SEED)
torch.manual_seed(INFERENCE_SEED)
torch.cuda.manual_seed_all(INFERENCE_SEED)

trainer = VoxelCATrainer.from_config(
    str(CHECKPOINT_CONFIG_PATH),
    config={
        # This is the checkpoint from your own training run, not the
        # repository's pretrained_models/Extra_dark_oak/Extra_dark_oak.pt.
        "name": "Extra_Dark_Oak_Inference",
        "pretrained_path": str(CHECKPOINT_PATH),
        "dataset_config": {
            "nbt_path": str(NBT_PATH)
        },
        "use_cuda": True,
        "device_id": DEVICE_ID,
        "visualize_output": False,
    },
)

if trainer.model.use_bce_loss != trainer.use_bce_loss:
    raise RuntimeError(
        "Checkpoint trainer/model use_bce_loss settings do not match."
    )

trainer.model.eval()

print("Scratch-trained model loaded successfully.")
print("Model device:", trainer.device)
print("Block categories:", trainer.num_categories)
print("Target voxel shape:", np.asarray(trainer.dataset.target_voxel).shape)


# ============================================================
# 4. GENERATE USING THE REPOSITORY'S OFFICIAL ROLLOUT METHOD
# ============================================================

print("\nGenerating structure for {} NCA updates...".format(STEPS))

# VoxelCATrainer.rollout() returns:
#   final_state, all_states (initial state plus each update), life_masks
# It uses the trainer's dataset seed/sample and the trained model.
with torch.no_grad():
    final_gpu, states_gpu, life_masks = trainer.rollout(steps=STEPS)

# Copy the saved states to CPU before plotting/animating so they do not
# remain allocated on the GPU for the full Matplotlib rendering process.
states = [state.detach().cpu() for state in states_gpu]
final = final_gpu.detach().cpu()

# Release GPU references held by the rollout list.
del states_gpu, final_gpu, life_masks
if torch.cuda.is_available():
    torch.cuda.empty_cache()

print("Generation completed.")
print("NCA updates:", len(states) - 1)
print("Captured states:", len(states))


# ============================================================
# 5. CONVERT AN NCA STATE INTO VOXEL OCCUPANCY AND COLORS
# ============================================================

def state_to_voxels(state):
    """Convert one NCA state to the repository's voxel orientation/colors."""
    # The model stores state as (batch, depth, height, width, channels).
    # The repository visualization convention is (batch, width, depth, height, channels).
    output = rearrange(
        state.detach().cpu().numpy(),
        "b d h w c -> b w d h c",
    )[0]

    # The first num_categories channels represent block-category logits.
    labels = np.argmax(
        output[..., : trainer.num_categories],
        axis=-1,
    ).astype(np.int32)

    colors = replace_colors(
        labels.copy(),
        trainer.dataset.target_color_dict,
    )

    # Category 0 is the empty/background category in this repository.
    filled = labels != 0
    return filled, colors, labels


# ============================================================
# 6. PLOTTING HELPER
# ============================================================

def draw_voxels(ax, filled, colors, title):
    # Use None for unoccupied cells, matching the repository's own
    # VoxelCATrainer.visualize() implementation.
    facecolors = np.asarray(colors, dtype=object).copy()
    facecolors[~filled] = None

    if np.any(filled):
        ax.voxels(
            filled,
            facecolors=facecolors,
            edgecolor="k",
            linewidth=0.08,
        )

    ax.set_title(title, fontsize=11, pad=12)
    ax.view_init(elev=25, azim=-55)
    ax.set_axis_off()

    if hasattr(ax, "set_box_aspect"):
        ax.set_box_aspect(filled.shape)

    ax.set_xlim(0, filled.shape[0])
    ax.set_ylim(0, filled.shape[1])
    ax.set_zlim(0, filled.shape[2])


# ============================================================
# 7. SAVE FINAL GENERATED PNG
# ============================================================

print("\nSaving final generated PNG...")

final_filled, final_colors, final_labels = state_to_voxels(final)
if not np.any(final_filled):
    raise RuntimeError(
        "The selected checkpoint generated no occupied voxels after {} updates: "
        "{}. The model has collapsed; inspect the shorter rollouts before training "
        "for more epochs.".format(STEPS, CHECKPOINT_PATH)
    )

fig = plt.figure(figsize=(10, 10))
ax = fig.add_subplot(111, projection="3d")
draw_voxels(
    ax,
    final_filled,
    final_colors,
    "Extra Dark Oak - Scratch-trained NCA ({} updates)".format(STEPS),
)
fig.tight_layout()

final_png = OUTPUT_DIR / "extra_dark_oak_scratch_final.png"
fig.savefig(str(final_png), dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", final_png)


# ============================================================
# 8. SAVE TARGET VS GENERATED COMPARISON PNG
# ============================================================

print("\nSaving target-versus-generated comparison...")

target = np.asarray(trainer.dataset.target_voxel)
target_colors = replace_colors(
    target.copy(),
    trainer.dataset.target_color_dict,
)
target_filled = target != 0

fig = plt.figure(figsize=(16, 8))
ax1 = fig.add_subplot(121, projection="3d")
draw_voxels(ax1, target_filled, target_colors, "Original NBT Target")

ax2 = fig.add_subplot(122, projection="3d")
draw_voxels(
    ax2,
    final_filled,
    final_colors,
    "Scratch-trained NCA - {} updates".format(STEPS),
)

fig.tight_layout()
comparison_png = OUTPUT_DIR / "extra_dark_oak_scratch_comparison.png"
fig.savefig(str(comparison_png), dpi=180, bbox_inches="tight")
plt.close(fig)
print("Saved:", comparison_png)


# ============================================================
# 9. CREATE THE NCA GROWTH VIDEO
# ============================================================

print("\nCreating NCA growth animation...")

if shutil.which("ffmpeg") is None:
    raise RuntimeError(
        "FFmpeg is missing. Install it inside the container with:\n"
        "apt-get update && apt-get install -y ffmpeg"
    )

fig = plt.figure(figsize=(9, 9))
ax = fig.add_subplot(111, projection="3d")
video_steps = list(range(0, STEPS + 1, VIDEO_FRAME_STRIDE))
if video_steps[-1] != STEPS:
    video_steps.append(STEPS)


def update(frame_index):
    step = video_steps[frame_index]
    ax.clear()
    filled, colors, _ = state_to_voxels(states[step])
    draw_voxels(
        ax,
        filled,
        colors,
        "Extra Dark Oak - NCA update {}/{}".format(step, STEPS),
    )
    return []


animation = FuncAnimation(
    fig,
    update,
    frames=len(video_steps),
    interval=1000.0 / FPS,
    repeat=False,
    blit=False,
)

video_path = OUTPUT_DIR / "extra_dark_oak_scratch_growth.mp4"
writer = FFMpegWriter(
    fps=FPS,
    bitrate=1800,
    metadata={
        "title": "3D Neural Cellular Automata - Extra Dark Oak (from scratch)",
        "artist": "3D Artefacts NCA",
    },
)

animation.save(str(video_path), writer=writer, dpi=110)
plt.close(fig)
print("Saved:", video_path)


# ============================================================
# 10. COMPLETION SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("ALL OUTPUTS GENERATED")
print("=" * 65)
print("Loaded checkpoint:", CHECKPOINT_PATH)
print("Checkpoint iteration:", checkpoint_iteration(CHECKPOINT_PATH))
print("Inference seed:", INFERENCE_SEED)
print("NCA rollout updates:", STEPS)
print("Final PNG:", final_png)
print("Comparison PNG:", comparison_png)
print("Growth video:", video_path)
print("GPU:", torch.cuda.get_device_name(DEVICE_ID))
print(
    "Peak GPU memory allocated: {:.1f} MB".format(
        torch.cuda.max_memory_allocated(DEVICE_ID) / (1024 ** 2)
    )
)
