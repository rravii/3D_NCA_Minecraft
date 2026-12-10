
import numpy as np
import torch
import nbtlib

from nbtlib import (
    File, Compound, List, Int, String
)

from artefact_nca.trainer.voxel_ca_trainer import VoxelCATrainer


# ------------------------------------------------
# CONFIGURATION: CHANGE THESE PATHS
# ------------------------------------------------

CONFIG_PATH = "D:\\BHT_Class\\3rd Semester\\AML\\3D_cluster\\3d-artefacts-nca\\checkpoints\\Extra_Dark_Oak_Soft_Finetune\\checkpoints\\final\\Extra_Dark_Oak_Soft_Finetune.yaml"
CHECKPOINT_PATH = "D:\\BHT_Class\\3rd Semester\\AML\\3D_cluster\\3d-artefacts-nca\\checkpoints\\Extra_Dark_Oak_Soft_Finetune\\checkpoints\\final\\Extra_Dark_Oak_Soft_Finetune.pt"
TARGET_NBT_PATH = "D:\\BHT_Class\\3rd Semester\\AML\\3D_cluster\\3d-artefacts-nca\\artefact_nca\\data\\structs_dataset\\nbts\\village\\Extra_dark_oak.nbt"

OUTPUT_PATH = "generated_nca.nbt"

STEPS = 100

# IMPORTANT:
# Replace these with the actual block names used
# by your training dataset.
#
# Class 0 = air
# Class 1 = block 1
# Class 2 = block 2

BLOCK_MAPPING = {
    0: "minecraft:air",
    1: "minecraft:stone",
    2: "minecraft:dirt",
}


# ------------------------------------------------
# LOAD TRAINED MODEL
# ------------------------------------------------

ct = VoxelCATrainer.from_config(
    CONFIG_PATH,
    config={
        "pretrained_path": CHECKPOINT_PATH,
        "dataset_config": {
            "nbt_path": TARGET_NBT_PATH
        },
        "use_cuda": False
    }
)

ct.model.eval()

# ------------------------------------------------
# GENERATE VOXEL OUTPUT
# ------------------------------------------------

with torch.no_grad():
    final, states, life_masks = ct.rollout(
        steps=STEPS
    )

# Convert output to category predictions.
# Official repository uses this same argmax approach.

output = final.detach().cpu().numpy()

# Expected output: batch, depth, height, width, channels
if output.ndim != 5:
    raise ValueError(f"Unexpected output shape: {output.shape}")

voxel_classes = np.argmax(
    output[..., :ct.num_categories],
    axis=-1
)[0]

print("Voxel shape:", voxel_classes.shape)
print("Classes:", np.unique(voxel_classes, return_counts=True))


# ------------------------------------------------
# CREATE MINECRAFT STRUCTURE NBT
# ------------------------------------------------

# Convert dimensions to Minecraft x,y,z ordering.
# Confirm orientation against your target structure.
voxel_classes = np.transpose(voxel_classes, (0, 2, 1))

palette_names = sorted(
    set(BLOCK_MAPPING.values()),
    key=lambda name: list(BLOCK_MAPPING.values()).index(name)
)

palette = []

for name in palette_names:
    palette.append(
        Compound({
            "Name": String(name)
        })
    )

palette_index = {
    name: index for index, name in enumerate(palette_names)
}

blocks = []

for x in range(voxel_classes.shape[0]):
    for y in range(voxel_classes.shape[1]):
        for z in range(voxel_classes.shape[2]):

            category = int(voxel_classes[x, y, z])

            if category == 0:
                continue

            if category not in BLOCK_MAPPING:
                raise ValueError(
                    f"No block mapping for class {category}"
                )

            block_name = BLOCK_MAPPING[category]

            blocks.append(
                Compound({
                    "pos": List[Int]([
                        Int(x), Int(y), Int(z)
                    ]),
                    "state": Int(palette_index[block_name])
                })
            )

# Structure NBT format
structure = Compound({
    "DataVersion": Int(1343),
    "size": List[Int]([
        Int(voxel_classes.shape[0]),
        Int(voxel_classes.shape[1]),
        Int(voxel_classes.shape[2])
    ]),
    "palette": List[Compound](palette),
    "blocks": List[Compound](blocks),
    "entities": List[Compound]([])
})

nbt_file = File(
    structure,
    root_name="structure"
)

nbt_file.save(OUTPUT_PATH)

print("NBT exported:", OUTPUT_PATH)
print("Total blocks:", len(blocks))
