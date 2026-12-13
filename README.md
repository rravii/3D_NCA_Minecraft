<div align="center">

# Growing 3D Artefacts with Neural Cellular Automata: retrained from scratch

Based on [real-itu/3d-artefacts-nca](https://github.com/real-itu/3d-artefacts-nca)
(Sudhakaran et al., ALIFE 2021, [arXiv:2103.08737](https://arxiv.org/abs/2103.08737)).

**[Open the interactive results page](docs/index.html)**

</div>

This README covers only what did not work in the original code and what was changed to fix it.
For the method itself, see the [original repository](https://github.com/real-itu/3d-artefacts-nca)
and the paper.

![Fortress wall gate: target (left) and the structure grown by the NCA (right)](docs/images/fortress_wall_gate.jpg)

## Results

Each model grows the structure 8 times from a fresh seed, and each result is compared with the
target after 64 steps (`train_nca.evaluate`).

| Model | Shape match (IoU) | Right block type | Volume vs target | Seeds that died |
|---|---|---|---|---|
| **Apartment block**, 49 block types (2026-12-11) | **0.981** | **97.9%** | 1.01× | 0 / 8 |
| **Mini castle**, 35 block types, damage-trained (2026-12-13) | **0.977** | **96.9%** | 1.01× | 0 / 8 |
| **Fortress wall gate** (2026-12-11) | **0.967** | **93.9%** | 1.01× | 0 / 8 |
| **Fortress wall gate**, damage fine-tune (2026-12-13) | 0.950 | 90.6% | 1.00× | 0 / 8 |
| **Dark oak tree** (2026-12-10) | 0.674 | 91.3% | 1.32× | 0 / 8 |
| *Failed:* fortress wall gate, before the fixes (2026-12-07) | 0.506 | 51.6% | 1.09× | 2 / 8 |
| *Failed:* dark oak tree, before the fixes (2026-12-07) | 0.529 | 91.9% | 1.78× | 0 / 8 |
| *Reference:* dark oak tree, authors' pretrained model | 0.743 | 98.1% | 1.30× | 0 / 8 |

1.00× volume = exactly as many blocks as the target. All models were trained for 20,000 iterations
from scratch, except the fortress damage fine-tune (the fortress model + 10,000 iterations).
In the [results page](docs/index.html) every model grows live in the browser. You can damage it
with a click and compare it with the original structure.

| Mini castle (damage-trained) | Apartment block | Dark oak tree |
|---|---|---|
| ![Mini castle](docs/images/mini_castle_damage.jpg) | ![Apartment block](docs/images/pixl_apartmentblock.jpg) | ![Dark oak tree](docs/images/extra_dark_oak.jpg) |

### Regrowth after damage

Grow for 64 steps, cut a sphere out of the structure (centred on a random block), let it regrow for
64 steps (`train_nca.evaluate_damage`). "Regrown" is the share of the IoU lost to the cut that came
back.

| Model | Trained with damage | Cut radius | IoU: grown → cut → regrown | Regrown |
|---|---|---|---|---|
| **Mini castle** (20×20×20 grid) | yes, from scratch | 4 (as in training) | 0.978 → 0.909 → **0.972** | **91%** |
| Mini castle | yes, from scratch | 6 (bigger than in training) | 0.978 → 0.775 → 0.913 | 68% |
| **Fortress wall gate**, damage fine-tune (30×30×30) | yes, fine-tuned | 6 | 0.945 → 0.837 → 0.924 | **81%** |
| Fortress wall gate | no | 6 | 0.966 → 0.856 → 0.934 | 72% |
| Apartment block | no | 6 | 0.980 → 0.880 → 0.919 | 39% |
| Dark oak tree | no | 6 | 0.676 → 0.623 → 0.635 | 22% |

Mini castle and fortress rows: mean of 6 tests of 8 cuts each. Apartment block and tree: one test of 8
cuts. The cut radius is the grid size ÷ 5, so the castle trained with smaller cuts than the fortress;
the two are not directly comparable.

- The **mini castle** grows back almost completely after the kind of cut it trained on, with the
  right block types (96.5% after regrowing vs 96.9% before). Bigger cuts stop at about 70%, even with
  twice as many regrow steps.
- **Damage fine-tuning the fortress** made it regrow more of the cut (81% vs 72%), but it grows
  slightly worse to begin with (IoU 0.945 vs 0.966), so it ends a little lower (0.924 vs 0.934).

## What did not work, and what was changed

### Loading targets and viewing results

| Problem | Change |
|---|---|
| Every training target had to be loaded by placing the `.nbt` file in a running Minecraft server (EvoCraft, `test-evocraft-py --interactive`, Java) and reading the blocks back over gRPC. Without the server, Hydra hid the real error behind `'str' object has no attribute 'condition'`. | [`utils/nbt_loader.py`](artefact_nca/utils/nbt_loader.py) builds the target grid without a server. Minecraft changes about half of the dataset's structures while placing them (beds and doors break, pistons fire, water flows), so the grid the server returned for each of the 91 non-empty structures was saved once in [`minecraft_snapshots/`](artefact_nca/data/structs_dataset/minecraft_snapshots) (388 KB). Before the server code was removed, the result was checked against the server: identical grids for all trained targets. Other `.nbt` files are read directly from the file. |
| Results could only be viewed by spawning them in Minecraft. | [`export_viewer.py`](export_viewer.py) builds one HTML page in which the trained network runs in the browser ([`viewer/nca.js`](viewer/nca.js)). After 10 steps it differs from PyTorch by at most 0.0005, with the same block in every cell ([test](tests/test_viewer_nca.py)). |

### Training from scratch

| Problem | Change | File |
|---|---|---|
| **Over-growth.** The tree's canopy grew into a solid blob, 1.9× the target volume. The air loss was averaged over all ~25,000 air voxels of the grid, almost all far away and trivially empty, so filling the gaps between leaves cost almost nothing. | The air loss only counts air within a 5×5×5 neighbourhood of the structure (`air_loss_dilation=5`). Volume dropped to 1.32×. | `trainer/voxel_ca_trainer.py` |
| **Growth died out.** With the original recipe (authors' config, original loss), a from-scratch run learned for ~600 iterations, then the growth died and never recovered. Gradient spikes of up to 4.7 million were measured. | Gradient clipping (max norm 1); zero or non-finite gradients are detected (and, since 2026-12-13, rolled back: see Damage training below); the update network's last layer starts at zero; learning rate 0.001 instead of 0.002; initial weight std 0.05 instead of 0.1. | `trainer/voxel_ca_trainer.py`, `model/voxel_ca_model.py`, `train_nca.py` |
| The IoU term added to the loss was the *hard* IoU, which has no gradient. | Differentiable soft-IoU (`soft_iou_weight=0.5`). | `trainer/voxel_ca_trainer.py` |
| **Seeds died.** The first fortress model lost 2 of 8 growths. | Two pool samples per batch restart from a fresh seed instead of one (`num_seed_resets=2`), and the alive channel is kept at 1 on target voxels. No seeds die in the new models. | `trainer/voxel_ca_trainer.py` |
| The rollout curriculum used in the first runs averaged ~44 steps, while results are grown for 64. | 48–64 steps per rollout, no curriculum. | `train_nca.py` |
| Crash with current PyTorch: `cross_entropy` needs int64 targets. | `targets.long()`. | `trainer/voxel_ca_trainer.py` |
| Config overrides were not applied reliably and were missing from the saved YAML; pretrained weights were loaded before the model was moved to the device. | Overrides are merged into the config before instantiation; weights load after the device setup. | `base/base_torch_trainer.py` |

### Damage training and fine-tuning

| Problem | Change |
|---|---|
| With `damage: true`, every damaged sample got the hole in the same place (a variable was reused), and the hole's centre could be anywhere in the grid, often in empty air. | Each damaged sample gets its own cut, centred on a random block of the structure; the cut cells become air. |
| **Damage training collapsed.** A fortress damage run from scratch learned to IoU loss 0.31, then every sample in a batch died (cells die when no neighbour is alive, and dead cells pass no gradient back). With zero gradient the weights never changed again, and the run stopped after 20 such steps at iteration 10,913. An earlier damage run stopped on non-finite gradients. | Collapse protection: the trainer keeps a copy of the model and optimizer every 50 healthy steps. After 10 steps in a row with zero or non-finite gradients it restores the older of the last two copies, halves the learning rate and carries on (`Rollback 1/5 ...` in the log). It stops only after 5 rollbacks. Settings: `rollback_after`, `snapshot_interval`, `max_rollbacks`. |
| There was no way to measure regrowth. | `train_nca.evaluate_damage`: grow, cut a sphere out of the structure, regrow, score. It runs after every training run and is shown for each model in the results page. |
| Fine-tuning (`pretrained_path`) restored the old optimizer, whose learning rate had decayed to ~13%. A fresh optimizer at the from-scratch rate is worse: its first step dropped the fortress from IoU 0.97 to 0.48. | `--pretrained` starts a fresh optimizer at learning rate 0.0001. |

The full diagnosis, ablation and learning curves are in [docs/training_notes.md](docs/training_notes.md).

## Compared with the authors' models

- **Apartment block: learns faster.** The training metric both runs logged (pool `iou_loss`, lower is
  better) at matched iterations:

  | Iterations | 1,000–1,500 | 2,000–2,500 | 3,000–3,500 | 4,200–4,700 |
  |---|---|---|---|---|
  | Authors | 0.580 | 0.494 | 0.359 | 0.257 |
  | This version | **0.498** | **0.401** | **0.285** | **0.228** |

  The authors' log stops at 4,700 iterations. Their target grid had 49 block categories and no
  padding, ours 50 with padding, so the two models can't be scored on the same grid.
- **Grown longer than trained (250 steps instead of 64):** the tree here keeps its score
  (IoU 0.674 → 0.680), while the authors' tree drops (0.743 → 0.683).
- **The tree is still less accurate** than the authors' at 64 steps (IoU 0.674 vs 0.743, block type
  91% vs 98%). It was still improving when training stopped.

## What still does not work

- **Regrowth from big cuts.** The damage-trained mini castle regrows 91% of a cut of the size it
  trained on, but only about 70% of a bigger one. Training with bigger cuts
  (`damage_radius_denominator` 3 or 4 instead of 5) should help; not tried yet.
- **Damage training from scratch on the fortress** has not been rerun since the collapse
  protection was added, so it is not yet known whether it beats the damage fine-tune.
- **Structures from newer Minecraft versions** (for example `moon_house-bloxelizer.nbt`) do not
  load: their palette uses `id` instead of `Name`, the house is wider than the 31-block area that is
  read, and 38% of its blocks (moss, spruce logs, cherry planks, ...) are not in the Minecraft 1.12
  block list and would all become stone.
- **Not every run succeeds.** One of the two fortress runs with the new recipe (2026-12-10, 22:49)
  died out completely; the rerun is the model shown above.

## Usage

Install as in the original (`pip install -e .`, tested with Python 3.8 and PyTorch 2.4.1). No
Minecraft server is needed.

```bash
python train_nca.py --list                                           # the 95 structures in the dataset
python train_nca.py --nbt fortress/fortress_wall_gate.nbt            # train from scratch
python train_nca.py --nbt mini_castle.nbt --set damage=true --batch-size 8   # with damage
python train_nca.py --nbt fortress/fortress_wall_gate.nbt --set damage=true \
    --pretrained trained_models/2026-12-11_fortress_wall_gate/fortress_wall_gate_From_Scratch.pt
                                                                     # damage fine-tune (lr 0.0001)
python export_viewer.py                                              # rebuild docs/index.html
```

Or use [`notebooks/Train_NCA_From_Scratch.ipynb`](notebooks/Train_NCA_From_Scratch.ipynb), where
only the Parameters cell needs editing (`TARGETS`, `DAMAGE = True` for damage training,
`PRETRAINED_PATH` to fine-tune). Restart the kernel after changing code under `artefact_nca/`:
the notebook reloads only `train_nca.py`. To add a model to the results page:
1. Copy its `final/` checkpoint folder to `trained_models/`.
2. Add an entry to [`viewer/models.yaml`](viewer/models.yaml).
3. Run `python export_viewer.py`.

`docs/index.html` is generated: edit [`viewer/template.html`](viewer/template.html) (page and
viewer code), [`viewer/nca.js`](viewer/nca.js) (the NCA in the browser) and `viewer/models.yaml`
instead. The page is one file so it opens without a server. Its code is readable; only the model
data at the end is not: each model's target grid and network weights are binary arrays stored as
base64 text, one model per line. The comparison images are separate files in `docs/images/`.

Tests: `python tests/test_nbt_loader.py`, `python tests/test_training_smoke.py`, and
`python tests/test_viewer_nca.py` (needs Node.js).

## Run history

| Run | Target | Settings | Result (IoU at 64 steps) |
|---|---|---|---|
| 2026-12-06 `Extra_Dark_Oak_From_Scratch` | Tree | Curriculum from 24 steps, soft-IoU off, air loss over the whole grid | 0.509, volume 1.92× |
| 2026-12-06 `Extra_Dark_Oak_Soft_Scratch` | Tree | + soft-IoU 0.2 | 0.504, volume 1.85× |
| 2026-12-07 `Extra_Dark_Oak_Soft_Finetune` | Tree | + 5,000 more iterations | 0.529, volume 1.78× |
| 2026-12-07 `Fortress_Wall_Gate_From_Scratch` | Fortress | As above, 10 hidden channels, [32, 32] update network | 0.506, 2 of 8 seeds die |
| 2026-12-10 ablation | Tree | Original vs old vs new recipe, 1,500–3,000 iterations each | Original recipe dies out; new recipe learns fastest |
| **2026-12-10 `Extra_dark_oak_From_Scratch`** | Tree | New recipe | **0.674**, volume 1.32× |
| 2026-12-10 22:49 `fortress_wall_gate_From_Scratch` | Fortress | New recipe | Collapsed, all 8 seeds died |
| **2026-12-11 `fortress_wall_gate_From_Scratch`** | Fortress | New recipe | **0.967** |
| **2026-12-11 `pixl_apartmentblock_From_Scratch`** | Apartment block | New recipe | **0.981** |
| 2026-12-13 09:11 `fortress_wall_gate_Damage_From_Scratch` | Fortress | New recipe + damage, batch 5 | Reached IoU loss 0.31, then collapsed repeatedly; stopped at iteration 10,913 (led to the collapse protection) |
| **2026-12-13 `fortress_wall_gate_Damage_Finetune`** | Fortress | Fortress model + 10,000 iterations with damage, lr 0.0001, batch 8 | **0.950**, regrows 81% |
| **2026-12-13 `mini_castle_Damage_From_Scratch`** | Mini castle | New recipe + damage, batch 8, collapse protection (no rollbacks needed) | **0.977**, regrows 91% |

## Credits

The model, the dataset and the original code are by Shyam Sudhakaran, Djordje Grbic, Siyan Li,
Adam Katona, Elias Najarro, Claire Glanois and Sebastian Risi
([real-itu/3d-artefacts-nca](https://github.com/real-itu/3d-artefacts-nca), MIT licence, see
[LICENSE](LICENSE)). Please cite their paper:

```
@inproceedings{Sudhakaran2021,
   title = {Growing 3D Artefacts and Functional Machines with Neural Cellular Automata},
   author = {Shyam Sudhakaran and Djordje Grbic and Siyan Li and Adam Katona and Elias Najarro and Claire Glanois and Sebastian Risi},
   booktitle = {2021 Conference on Artificial Life},
   year = {2021},
   url = {https://arxiv.org/abs/2103.08737}
}
```
