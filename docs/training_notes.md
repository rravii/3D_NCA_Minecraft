# Training notes: why training from scratch failed, and the fix

These notes go with the [README](../README.md). They follow the work on the dark oak tree
(`village/Extra_dark_oak.nbt`), the target on which the problems were found. The same recipe
was then used, unchanged, for the fortress wall gate and the apartment block.

All scores come from `train_nca.evaluate()`: grow the structure 8 times from a fresh seed with
different random seeds and compare with the target.
- **IoU**: overlap of occupied voxels (block vs air) with the target; 1.0 = identical shape.
- **Right block type** (`class_acc`): fraction of the target's voxels predicted with the correct block.
- **Fill**: grown voxels ÷ target voxels; above 1 means over-growth.
- **Dead**: seeds whose growth died out (IoU < 0.05).

The `iou_loss` written to TensorBoard is measured on the training pool rather than from a fresh
seed, so it is not directly comparable with these scores.

## 1. Diagnosis and ablation test

### Symptom
The early models got almost every target voxel right (97% correct block type) but grew almost as much material again where there should be air: fill 1.92×. The gaps between leaves were filled in solid.

### Ablation: original recipe vs our recipe
To see whether our code changes caused this, two models were trained side by side from scratch on the tree for 1,500 iterations (checkpoints not included in the repository):

| Run | Recipe | Outcome |
|---|---|---|
| `abl_orig` | All our changes reverted in memory: original loss, no clipping, normal-initialised last layer, fixed 64 steps, lr 0.002, std 0.1 (the authors' `extra_dark_oak.yaml`) | Learned until iteration ~600 (pool IoU loss 0.87), then **the growth died**: IoU loss 0.99, gradient norm 0.004. It could not recover, so it was stopped at iteration 1,158. |
| `abl_current` | Our recipe from the first runs | Survived; pool IoU loss about 0.79. Gradient spikes up to 4.7 × 10⁶ were absorbed by clipping. |

**Conclusion:** the original recipe is fragile. The authors' own run survived, but our reproduction of it did not, so reverting our stability changes was not the answer. The over-growth had another cause.

### Cause: the air penalty was diluted
Without BCE, the loss has two parts:
- a block-type loss averaged over the target's voxels (1,623 for the tree);
- an air loss averaged over **all** air voxels in the 30×30×30 grid (about 25,400).

Almost all air voxels are far from the tree and trivially empty. The ~1,500 wrongly filled voxels inside the canopy therefore made up only ~6% of the air average, while the target voxels had a loss of their own. Filling a gap cost the model very little; leaving out a leaf cost a lot. So it learned to fill the convex hull of the canopy.

---

## 2. The fix and the improved recipe

1. **Air loss only near the structure** (`air_loss_dilation=5`). The air loss is averaged only over air voxels within a 5×5×5 neighbourhood of the target (a max-pool dilation of the target mask), so filling a gap is penalised at full strength. Setting `0` restores the original behaviour.
2. **Train at the length used for inference.** 48–64 steps per rollout with no curriculum (the earlier curriculum finished after 250 iterations and then averaged ~44 steps, while results were rendered at 64).
3. **`soft_iou_weight` 0.5** (was 0.2).
4. **`num_seed_resets` 2**.
5. **Kept**: lr 0.001, init std 0.05, zero-initialised last layer, gradient clipping, the alive term, the sample pool.

These defaults live in `train_nca.DEFAULT_RECIPE`; the model size comes from `pretrained_models/Extra_dark_oak/extra_dark_oak.yaml` (12 hidden channels, [64, 64] update network).

### Short validation before the full run
Before the 7-hour run, 3,000 iterations of the new recipe were compared with the first from-scratch run's checkpoint at the same iteration :

| At iteration 3,000 | Old recipe | New recipe |
|---|---|---|
| IoU | 0.258 | **0.339** |
| Fill | 3.5× | **2.1×** |
| IoU, iteration 1,500 → 3,000 | 0.237 → 0.258 | 0.244 → 0.339 |

![Old vs new recipe after 3,000 iterations](images/ablation_old_vs_new_iter3000.png)

---

## 3. Full run: learning curve

Run `2026-12-10-13:54:38_Extra_dark_oak_From_Scratch` (in `trained_models/2026-12-10_extra_dark_oak/`), 20,000 iterations, about 7.7 hours on a Tesla P100:

| Iteration | 5,000 | 10,000 | 15,000 | 19,900 |
|---|---|---|---|---|
| IoU (64 steps) | 0.426 | 0.563 | 0.641 | 0.682* |
| Fill | 1.73× | 1.51× | 1.34× | 1.32× |
| Right block type | 0.723 | 0.858 | 0.892 | 0.924 |

\* Checkpoint of iteration 19,900. The final checkpoint scores 0.674 (the evaluation used in the README and the results page).

IoU was still rising at the end, but more slowly. The learning rate had decayed to about 14% of its starting value (`ExponentialLR`, gamma 0.9999).

### What is still missing
The small holes and single scattered leaves in the canopy. Each cell only sees its 3×3×3 neighbourhood, so a near-random leaf pattern is the hardest thing for an NCA to reproduce; the authors' model does not reproduce it exactly either. A block-for-block copy of this tree is not a realistic goal. Simpler targets do much better: the authors' logs show PlainVillageHouse reaching an IoU loss of about 0.002.

---

## 4. Next steps

1. **Continue training the tree** for another ~10,000 iterations with a fresh learning rate
   (resuming with `pretrained_path` currently also restores the decayed one).
2. **A larger model for the tree** if progress stalls: e.g. 16 hidden channels and a [96, 96]
   update network (about 1.5× training time).
3. **Train with damage** (`damage: true`) to make regrowth after damage a trained ability.
4. **Find out why one fortress run collapsed** (2026-12-10, 22:49) while the rerun succeeded,
   e.g. by training the same target with several seeds.
