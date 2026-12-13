"""Targets are loaded without Minecraft and match what the models were trained on.

Run:  python tests/test_nbt_loader.py
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from artefact_nca.utils.nbt_loader import (  # noqa: E402
    NBT_ROOT, SNAPSHOT_ROOT, block_names, file_sha1, grid_from_world, load_nbt_target, load_world,
)

# Block types of the trained targets (category order = the model's output channels).
TRAINED = {
    "village/Extra_dark_oak.nbt": ["air", "leaves2", "log2"],
    "fortress/fortress_wall_gate.nbt": [
        "air", "prismarine", "quartz_block", "quartz_stairs", "sea_lantern", "stone_slab", "torch"],
    "pixl_apartmentblock.nbt": 50,   # number of categories
}


def test_trained_targets():
    for rel, expected in TRAINED.items():
        target, uvd, colours = load_nbt_target(str(NBT_ROOT / rel))
        names = block_names(uvd)
        assert target.shape == (30, 30, 30), (rel, target.shape)
        assert target.min() == 0 and target.max() == len(names) - 1
        if isinstance(expected, list):
            assert names == expected, (rel, names)
        else:
            assert len(names) == expected, (rel, len(names))
        assert len(colours) == len(names)


def test_snapshots_match_files():
    snaps = sorted(SNAPSHOT_ROOT.rglob("*.npz"))
    assert len(snaps) == 91, len(snaps)
    for s in snaps:
        nbt = NBT_ROOT / s.relative_to(SNAPSHOT_ROOT).with_suffix(".nbt")
        assert nbt.is_file(), nbt
        assert str(np.load(str(s))["sha1"]) == file_sha1(nbt), "snapshot out of date: {}".format(s)
        world, source = load_world(str(nbt))
        assert source == "snapshot"


def test_file_fallback():
    # Structures without Minecraft physics give the same grid from the file alone.
    nbt = str(NBT_ROOT / "village/Extra_dark_oak.nbt")
    from artefact_nca.utils.nbt_loader import world_from_nbt
    a, _ = grid_from_world(world_from_nbt(nbt))
    b, _, _ = load_nbt_target(nbt)
    assert (a == b).all()


if __name__ == "__main__":
    test_trained_targets()
    test_snapshots_match_files()
    test_file_fallback()
    print("OK")
