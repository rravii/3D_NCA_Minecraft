"""Load a Minecraft structure (.nbt) as a voxel grid of block ids, without Minecraft.

The original code placed the structure in a running EvoCraft Minecraft server and read
the blocks back over gRPC. Minecraft changes some structures while placing them (beds
and doors without their other half break, pistons fire, water flows), so the grid is not
always what the file says. To keep exactly the targets the models were trained on, the
grids the server returned for all structures of the bundled dataset were saved once in
`data/structs_dataset/minecraft_snapshots/` and are used here. Any other .nbt file is
read directly from the file.

The steps reproduced from the original code (block_loader.get_block_array):
  1. Each block name is mapped to an EvoCraft block id; names unknown to Minecraft 1.12
     become stone.
  2. Blocks are placed in file order, so a later block at the same position wins.
  3. Only the cube that was read back is kept: x and z offsets 0..load_range,
     y offsets 0..2*load_range (load_range=30).
  4. The grid is cropped to the non-air blocks and padded to a cube whose side is a
     multiple of 10 (centred in x and z, structure on the floor in y).
  5. Block ids are renumbered 0..K-1 with air = 0 and the others in id order.
"""
import hashlib
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import nbtlib
import numpy as np
from matplotlib.colors import rgb2hex

from artefact_nca.utils.block_types import AIR, BLOCK_IDS, BLOCK_NAMES, STONE

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "structs_dataset"
NBT_ROOT = DATA_ROOT / "nbts"
# What the Minecraft server returned for each structure of the dataset (see README).
SNAPSHOT_ROOT = DATA_ROOT / "minecraft_snapshots"


def block_id(name: str) -> int:
    """'minecraft:oak_log' -> EvoCraft block id (stone if Minecraft 1.12 has no such block)."""
    return BLOCK_IDS.get(str(name).split(":")[-1].lower(), STONE)


def read_nbt_blocks(nbt_path: str) -> List[Tuple[Tuple[int, int, int], int]]:
    """[((x, y, z), block id), ...] in file order."""
    root = nbtlib.load(str(nbt_path)).root
    palette = [block_id(p["Name"]) for p in root["palette"]]
    return [
        ((int(b["pos"][0]), int(b["pos"][1]), int(b["pos"][2])), palette[int(b["state"])])
        for b in root["blocks"]
    ]


def _apply_block_priority(blocks, block_priority, place_block_priority_first):
    """Same ordering as BlockBuffer.send_nbt_to_server in the original code."""
    if not block_priority:
        return blocks
    types = set(t for _, t in blocks)
    priority = [b for b in block_priority if b in types]
    for b in priority:
        types.remove(b)
    order = list(types)
    for b in priority:
        if place_block_priority_first:
            order.insert(0, b)
        else:
            order.append(b)
    return sorted(blocks, key=lambda item: order.index(item[1]))


def _roundup(x: int) -> int:
    return int(math.ceil(x / 10.0)) * 10


def get_color_dict(unique_vals: Iterable[Any]) -> Dict[str, Optional[str]]:
    """Random but fixed colour per category (index 0 = air = None), as in the original."""
    unique_vals = list(unique_vals)
    state = np.random.RandomState(0)
    colors = [None] + [rgb2hex(c) for c in state.uniform(0, 1, (len(unique_vals), 3))]
    return {str(i): colors[i] for i in range(len(unique_vals))}


def world_from_nbt(nbt_path: str, load_range: int = 30, block_priority=(), place_block_priority_first=True):
    """Block ids [x, z, y] of the area the original code read back from Minecraft,
    built from the file alone (no Minecraft physics, see module docstring)."""
    blocks = _apply_block_priority(
        read_nbt_blocks(nbt_path), list(block_priority), place_block_priority_first
    )
    sx, sy, sz = load_range + 1, 2 * load_range + 1, load_range + 1
    world = np.full((sx, sz, sy), AIR, dtype=np.int64)
    for (x, y, z), t in blocks:
        if 0 <= x < sx and 0 <= y < sy and 0 <= z < sz:
            world[x, z, y] = t
    return world


def snapshot_path(nbt_path: str) -> Optional[Path]:
    """Snapshot file for a structure of the bundled dataset, or None."""
    p = Path(nbt_path).resolve()
    try:
        rel = p.relative_to(NBT_ROOT.resolve())
    except ValueError:
        return None
    s = SNAPSHOT_ROOT / rel.with_suffix(".npz")
    return s if s.is_file() else None


def load_world(nbt_path: str, load_range: int = 30, block_priority=(), place_block_priority_first=True):
    """(world, source): the Minecraft snapshot if there is a matching one, else the file."""
    snap = snapshot_path(nbt_path)
    if block_priority:  # only blocks that occur in the structure change the placing order
        present = {t for _, t in read_nbt_blocks(nbt_path)}
        block_priority = [b for b in block_priority if b in present]
    if snap is not None and load_range == 30 and not list(block_priority):
        data = np.load(str(snap))
        if str(data["sha1"]) == file_sha1(nbt_path):
            return data["world"].astype(np.int64), "snapshot"
    return world_from_nbt(nbt_path, load_range, block_priority, place_block_priority_first), "nbt"


def grid_from_world(
    world: np.ndarray,
    unequal_padding: bool = False,
    padding: Optional[List[Tuple[int, int]]] = None,
    no_padding: bool = False,
):
    """Crop, pad and renumber exactly like get_block_array() in the original code."""
    unique_vals = sorted(set(np.unique(world).tolist()) | {AIR})
    unique_vals.remove(AIR)
    unique_vals.insert(0, AIR)
    lookup = np.zeros(len(BLOCK_NAMES), dtype=np.int64)
    lookup[unique_vals] = np.arange(len(unique_vals))
    grid = lookup[world]

    occupied = np.argwhere(grid > 0)
    if len(occupied) == 0:
        raise ValueError("the structure has no blocks inside the loaded area")
    lo, hi = occupied.min(0), occupied.max(0)
    sub = grid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1]

    side = _roundup(max(sub.shape))
    differences = [side - s for s in sub.shape]
    if unequal_padding:
        differences = [_roundup(s) - s for s in sub.shape]
    if no_padding:
        padding = [(0, 0)] * 3
    if padding is None:
        padding = []
        for i, d in enumerate(differences):
            if i == 2:  # height: the structure stands on the floor
                padding.append((0, d))
                continue
            left = right = d // 2
            if left + right + sub.shape[i] < side:
                right += 1
            padding.append((left, right))
    target = np.pad(sub, [tuple(p) for p in padding])
    unique_val_dict = {str(i): v for i, v in enumerate(unique_vals)}
    return target, unique_val_dict


def load_nbt_target(
    nbt_path: str,
    load_range: int = 30,
    unequal_padding: bool = False,
    padding: Optional[List[Tuple[int, int]]] = None,
    no_padding: bool = False,
    block_priority: Iterable[int] = (),
    place_block_priority_first: bool = True,
    verbose: bool = True,
):
    """Return (target, unique_val_dict, color_dict).

    target          int array [x, z, y] of category indices (0 = air)
    unique_val_dict {"category index": EvoCraft block id}
    color_dict      {"category index": hex colour or None}
    """
    world, source = load_world(nbt_path, load_range, block_priority, place_block_priority_first)
    if verbose and source == "nbt":
        print(
            "Note: {} has no Minecraft snapshot; it is read straight from the file, "
            "so doors, beds, water etc. are kept as written (Minecraft might change them).".format(
                Path(nbt_path).name
            )
        )
    target, unique_val_dict = grid_from_world(world, unequal_padding, padding, no_padding)
    return target, unique_val_dict, get_color_dict(unique_val_dict.values())


def file_sha1(path: str) -> str:
    with open(str(path), "rb") as f:
        return hashlib.sha1(f.read()).hexdigest()


def block_names(unique_val_dict: Dict[str, int]) -> List[str]:
    """Category index -> block name, e.g. ['air', 'dark_oak_log', 'leaves2']."""
    return [BLOCK_NAMES[int(unique_val_dict[str(i)])] for i in range(len(unique_val_dict))]
