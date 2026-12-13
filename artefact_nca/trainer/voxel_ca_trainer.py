import copy
from enum import Enum
from typing import Any, Dict, List, Optional

import attr
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from einops import rearrange
from hydra.utils import instantiate
from IPython.display import clear_output
from tqdm import tqdm

# internal
from artefact_nca.base.base_torch_trainer import BaseTorchTrainer
from artefact_nca.dataset.voxel_dataset import VoxelDataset
from artefact_nca.model.voxel_ca_model import VoxelCAModel
from artefact_nca.utils.voxel_utils import replace_colors


# zero out a cube
def damage_cube(state, x, y, z, half_width):

    damaged = state.clone()

    x_dim = state.shape[1]
    y_dim = state.shape[2]
    z_dim = state.shape[3]

    from_x = np.clip(x - half_width, a_min=0, a_max=x_dim)
    from_y = np.clip(y - half_width, a_min=0, a_max=y_dim)
    from_z = np.clip(z - half_width, a_min=0, a_max=z_dim)

    to_x = np.clip(x + half_width, a_min=0, a_max=x_dim)
    to_y = np.clip(y + half_width, a_min=0, a_max=y_dim)
    to_z = np.clip(z + half_width, a_min=0, a_max=z_dim)

    damaged[:, from_x:to_x, from_y:to_y, from_z:to_z, :] = 0
    return damaged


# zero out a sphere
def damage_sphere(state, x, y, z, radius):

    damaged = state.clone()

    x_ = list(range(state.shape[1]))
    y_ = list(range(state.shape[2]))
    z_ = list(range(state.shape[3]))

    x_, y_, z_ = np.meshgrid(x_, y_, z_, indexing="ij")

    dist_squared = (x_ - x) * (x_ - x) + (y_ - y) * (y_ - y) + (z_ - z) * (z_ - z)
    not_in_sphere = dist_squared > (radius * radius)
    damaged = state * not_in_sphere
    return damaged


@attr.s
class VoxelCATrainer(BaseTorchTrainer):

    _config_name_: str = "voxel"

    damage_radius_denominator: int = attr.ib(default=5)
    use_iou_loss: bool = attr.ib(default=True)
    soft_iou_weight: float = attr.ib(default=0.2)
    # Air loss is averaged only over air voxels within this cube (kernel size) around
    # the target. 0 = average over all air voxels (original behaviour).
    air_loss_dilation: int = attr.ib(default=5)
    # How many pool samples per batch are reset to a fresh seed (original: 1).
    num_seed_resets: int = attr.ib(default=2)
    use_bce_loss: bool = attr.ib(default=False)
    use_sample_pool: bool = attr.ib(default=True)
    num_hidden_channels: Optional[int] = attr.ib(default=12)
    num_categories: Optional[int] = attr.ib(default=None)
    use_dataset: bool = attr.ib(default=True)
    use_model: bool = attr.ib(default=True)
    half_precision: bool = attr.ib(default=False)
    use_rollout_curriculum: bool = attr.ib(default=False)
    rollout_curriculum_stage_epochs: int = attr.ib(default=4000)
    min_steps: int = attr.ib(default=48)
    max_steps: int = attr.ib(default=64)
    damage: bool = attr.ib(default=False)
    num_damaged: int = attr.ib(default=2)
    # Collapse protection (see train_func): after `rollback_after` steps in a row with
    # zero or non-finite gradients, restore the older of the two latest snapshots
    # (taken every `snapshot_interval` healthy steps) and halve the learning rate.
    # Training stops only after `max_rollbacks` rollbacks.
    rollback_after: int = attr.ib(default=10)
    max_rollbacks: int = attr.ib(default=5)
    snapshot_interval: int = attr.ib(default=50)
    torch_seed: Optional[int] = attr.ib(default=None)
    update_dataset: bool = attr.ib(default=True)
    seed: Optional[Any] = attr.ib(default=None)

    def post_dataset_setup(self):
        self.seed = self.dataset.get_seed(1)
        self.num_categories = self.dataset.num_categories
        self.num_channels = self.dataset.num_channels
        self.model_config["living_channel_dim"] = self.num_categories

    def get_seed(self, batch_size=1):
        return self.dataset.get_seed(batch_size)

    def sample_batch(self, batch_size: int):
        return self.dataset.sample(batch_size)

    def log_epoch(self, train_metrics, epoch):
        for metric in train_metrics:
            self.tensorboard_logger.log_scalar(
                train_metrics[metric], metric, step=epoch
            )

    def rank_loss_function(self, x, targets):
        x = rearrange(x, "b d h w c -> b c d h w").to(self.device)
        out = torch.mean(
            F.cross_entropy(
                x[:, : self.num_categories, :, :, :].float(), targets, reduction="none"
            ),
            dim=[-2, -3, -1],
        )
        return out

    def damage_radius(self, shape=None):
        shape = shape if shape is not None else self.dataset.targets.shape[1:4]
        return max(1, int(max(shape)) // self.damage_radius_denominator)

    def damage_cells(self, state, centre, radius):
        """Turn every cell within `radius` of `centre` (d, h, w) into air, in place.

        state is one sample [d, h, w, c]; a dead cell is all zeros except the air logit,
        the same as what the life mask leaves behind (VoxelCAModel.update).
        """
        d, h, w = state.shape[:3]
        zz, yy, xx = torch.meshgrid(
            torch.arange(d, device=state.device),
            torch.arange(h, device=state.device),
            torch.arange(w, device=state.device),
            indexing="ij",
        )
        inside = (zz - int(centre[0])) ** 2 + (yy - int(centre[1])) ** 2 + (xx - int(centre[2])) ** 2 <= radius ** 2
        state[inside] = 0.0
        state[..., 0][inside] = 1.0
        return state

    def random_damage_centre(self):
        """A random block of the target, so the cut always removes part of the structure."""
        occupied = torch.nonzero(self.dataset.targets[0] > 0)
        return occupied[torch.randint(len(occupied), (1,)).item()]

    def apply_damage(self, batch, num_damaged=None):
        """Cut a sphere out of the last `num_damaged` samples of the batch.

        train_iter sorts the batch by loss, so these are the best-grown samples, as in
        the Growing NCA paper. Each sample gets its own random centre on the target
        (the original reused the first centre and could cut empty air).
        """
        if num_damaged is None:
            num_damaged = self.num_damaged
        r = self.damage_radius(batch.shape[1:4])
        for i in range(1, min(num_damaged, batch.shape[0]) + 1):
            self.damage_cells(batch[-i], self.random_damage_centre(), r)
        return batch

    def visualize(self, out):
        prev_batch = out["prev_batch"]
        post_batch = out["post_batch"]
        prev_batch = rearrange(prev_batch, "b d h w c -> b w d h c")
        post_batch = rearrange(post_batch, "b d h w c -> b w d h c")
        prev_batch = replace_colors(
            np.argmax(prev_batch[:, :, :, :, : self.num_categories], -1),
            self.dataset.target_color_dict,
        )
        post_batch = replace_colors(
            np.argmax(post_batch[:, :, :, :, : self.num_categories], -1),
            self.dataset.target_color_dict,
        )
        clear_output()
        vis0 = prev_batch[:5]
        vis1 = post_batch[:5]
        num_cols = len(vis0)
        vis0[vis0 == "_empty"] = None
        vis1[vis1 == "_empty"] = None
        print("Before --- After")
        fig = plt.figure(figsize=(15, 10))
        for i in range(1, num_cols + 1):
            ax0 = fig.add_subplot(1, num_cols, i, projection="3d")
            ax0.voxels(vis0[i - 1], facecolors=vis0[i - 1], edgecolor="k")
            ax0.set_title("Index {}".format(i))
        for i in range(1, num_cols + 1):
            ax1 = fig.add_subplot(2, num_cols, i + num_cols, projection="3d")
            ax1.voxels(vis1[i - 1], facecolors=vis1[i - 1], edgecolor="k")
            ax1.set_title("Index {}".format(i))
        plt.subplots_adjust(bottom=0.005)
        plt.show()

    def rollout(self, initial=None, steps=100):
        if initial is None:
            initial, _, _ = self.sample_batch(1)
        if not isinstance(initial, torch.Tensor):
            initial = torch.from_numpy(initial).to(self.device)
        bar = tqdm(np.arange(steps))
        out = [initial]
        life_masks = [None]
        for i in bar:
            x, life_mask = self.model(out[-1], 1, return_life_mask=True)
            life_masks.append(life_mask)
            out.append(x)
        return out[-1], out, life_masks

    def update_dataset_function(self, out, indices):
        with torch.no_grad():
            if self.half_precision:
                self.dataset.data[indices, :] = out.detach().type(torch.float16)
            else:
                self.dataset.data[indices, :] = out.detach()

    def iou(self, out, targets):
        targets = torch.clamp(targets, min=0, max=1)
        out = torch.clamp(
            torch.argmax(out[:, : self.num_categories, :, :, :], 1), min=0, max=1
        )
        intersect = torch.sum(out & targets).float()
        union = torch.sum(out | targets).float()
        o = (union - intersect) / (union + 1e-8)
        return o

    def soft_iou_loss(self, out, targets):
        probabilities = F.softmax(
            out[:, : self.num_categories, :, :, :].float(), dim=1
        )
        predicted_occupancy = 1.0 - probabilities[:, 0]
        target_occupancy = (targets > 0).to(predicted_occupancy.dtype)

        dims = (1, 2, 3)
        intersection = (predicted_occupancy * target_occupancy).sum(dim=dims)
        union = (
            predicted_occupancy
            + target_occupancy
            - predicted_occupancy * target_occupancy
        ).sum(dim=dims)
        return (1.0 - (intersection + 1e-8) / (union + 1e-8)).mean()

    def get_loss(self, x, targets):
        iou_loss = x.new_zeros(())
        if self.use_iou_loss:
            iou_loss = self.iou(x, targets)
        if self.use_bce_loss:
            target_counts = torch.bincount(
                targets.reshape(-1).long(), minlength=self.num_categories
            ).to(dtype=torch.float32)
            class_weights = target_counts.sum() / (
                self.num_categories * target_counts.clamp_min(1.0)
            )
            class_loss = F.cross_entropy(
                x[:, : self.num_categories, :, :, :],
                targets.long(),
                weight=class_weights.to(device=x.device),
            )
            alive = torch.clip(x[:, self.num_categories, :, :, :], 0.0, 1.0)
            alive_target_cells = torch.clip(targets, 0, 1).float()
            alive_loss = torch.nn.MSELoss()(alive, alive_target_cells)
        else:
            class_loss = F.cross_entropy(
                x[:, : self.num_categories, :, :, :], targets.long(), ignore_index=0
            )
            if self.air_loss_dilation > 0:
                # Penalise filled voxels only where air sits near the structure.
                # Averaging over the whole (mostly trivially empty) grid dilutes the
                # penalty for filling gaps, which makes the NCA grow solid blobs.
                k = self.air_loss_dilation
                occupied = (targets > 0).float().unsqueeze(1)
                near = F.max_pool3d(occupied, k, stride=1, padding=k // 2).squeeze(1) > 0
                air_near = near & (targets == 0)
                ce = F.cross_entropy(
                    x[:, : self.num_categories, :, :, :],
                    targets.long(),
                    reduction="none",
                )
                alive_loss = ce[air_near].mean() if air_near.any() else ce.sum() * 0.0
            else:
                weight = torch.zeros(self.num_categories)
                weight[0] = 1.0
                alive_loss = F.cross_entropy(
                    x[:, : self.num_categories, :, :, :],
                    targets.long(),
                    weight=weight.to(self.device),
                )
        loss = 0.5 * class_loss + 0.5 * alive_loss
        if not self.use_bce_loss:
            fg_mask = targets > 0
            if fg_mask.any():
                # Keep alive > alpha_living_threshold on living target voxels without penalizing air cells.
                fg_alive = torch.clamp(
                    x[:, self.num_categories, :, :, :][fg_mask], 0.0, 1.0
                )
                fg_alive_loss = F.mse_loss(fg_alive, torch.ones_like(fg_alive))
                loss = loss + 0.1 * fg_alive_loss
        if self.soft_iou_weight > 0:
            loss = loss + self.soft_iou_weight * self.soft_iou_loss(x, targets)
        return loss, iou_loss

    def get_loss_for_single_instance(self, x, rearrange_input=False):
        if rearrange_input:
            x = rearrange(x, "b d h w c -> b c d h w")
        batch, targets, indices = self.sample_batch(1)
        return self.get_loss(x, targets)

    def train_func(self, x, targets, steps=1):
        self.optimizer.zero_grad()
        self.model.train()
        if steps > 0:
            x = self.model(x, steps=steps)
        loss, iou_loss = self.get_loss(
            rearrange(x, "b d h w c -> b c d h w"), targets
        )

        loss.backward()
        gradients = [
            p.grad.detach().norm()
            for p in self.model.parameters()
            if p.grad is not None
        ]
        if not gradients:
            raise RuntimeError("Training loss produced no model gradients.")
        gradient_norm = torch.stack(gradients).norm()
        healthy = bool(torch.isfinite(gradient_norm)) and gradient_norm.item() > 0.0

        if not healthy:
            # Every sample died (zero gradient: dead cells pass none back through the
            # life mask) or the gradient blew up. Skip the step; the pool is not updated
            # either (train_iter checks gradient_norm > 0).
            self.optimizer.zero_grad()
            self._bad_steps = getattr(self, "_bad_steps", 0) + 1
            if self._bad_steps >= self.rollback_after:
                self._rollback(
                    "zero" if torch.isfinite(gradient_norm) else "non-finite"
                )
            return {
                "out": x,
                "metrics": self._metrics(loss, iou_loss, 0.0),
                "loss": loss,
            }

        self._bad_steps = 0
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()
        self.scheduler.step()
        self._healthy_steps = getattr(self, "_healthy_steps", 0) + 1
        if self._healthy_steps % self.snapshot_interval == 0:
            self._take_snapshot()
        return {
            "out": x,
            "metrics": self._metrics(loss, iou_loss, gradient_norm.item()),
            "loss": loss,
        }

    def _metrics(self, loss, iou_loss, gradient_norm):
        return {
            "loss": loss.item(),
            "iou_loss": iou_loss.item(),
            "gradient_norm": gradient_norm,
            "lr": self.optimizer.param_groups[0]["lr"],
            "rollbacks": getattr(self, "_rollbacks", 0),
        }

    def _take_snapshot(self):
        """Keep the two latest healthy states (on the GPU; the model is small)."""
        snap = {
            "model": {k: v.detach().clone() for k, v in self.model.state_dict().items()},
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
            "scheduler": copy.deepcopy(self.scheduler.state_dict()),
        }
        self._snapshots = (getattr(self, "_snapshots", []) + [snap])[-2:]

    def _rollback(self, kind):
        """Restore the older snapshot, halve the learning rate, carry on.

        The older one is used because the latest may already be on the way to the
        collapse. Raises when there is no snapshot yet or after max_rollbacks.
        """
        msg = "{} gradients for {} steps in a row".format(kind, self._bad_steps)
        snapshots = getattr(self, "_snapshots", [])
        self._rollbacks = getattr(self, "_rollbacks", 0) + 1
        if not snapshots:
            raise RuntimeError(
                "Training collapsed ({}) before the first snapshot "
                "(taken after {} healthy steps). Try a lower learning rate.".format(
                    msg, self.snapshot_interval
                )
            )
        if self._rollbacks > self.max_rollbacks:
            raise RuntimeError(
                "Training collapsed ({}) again after {} rollbacks. "
                "Try a lower learning rate.".format(msg, self.max_rollbacks)
            )
        snap = snapshots[0]
        self.model.load_state_dict(snap["model"])
        self.optimizer.load_state_dict(copy.deepcopy(snap["optimizer"]))
        self.scheduler.load_state_dict(copy.deepcopy(snap["scheduler"]))
        for group in self.optimizer.param_groups:
            group["lr"] *= 0.5
        self._snapshots = [snap]
        self._bad_steps = 0
        tqdm.write(
            "Rollback {}/{}: {}; restored weights from a healthy step, lr now {:.2e}".format(
                self._rollbacks, self.max_rollbacks, msg, self.optimizer.param_groups[0]["lr"]
            )
        )

    def get_rollout_max_steps(self, iteration):
        if not self.use_rollout_curriculum:
            return self.max_steps
        if self.rollout_curriculum_stage_epochs < 1:
            raise ValueError("rollout_curriculum_stage_epochs must be positive.")
        if self.max_steps <= self.min_steps:
            raise ValueError("max_steps must be greater than min_steps.")

        max_updates_by_stage = (16, 24, 32, 48, 64)
        stage = min(
            iteration // self.rollout_curriculum_stage_epochs,
            len(max_updates_by_stage) - 1,
        )
        stage_max_steps = min(self.max_steps, max_updates_by_stage[stage] + 1)
        return max(self.min_steps + 1, stage_max_steps)

    def train_iter(self, batch_size=32, iteration=0):
        batch, targets, indices = self.sample_batch(batch_size)
        if self.use_sample_pool:
            with torch.no_grad():
                loss_rank = (
                    self.rank_loss_function(batch, targets)
                    .detach()
                    .cpu()
                    .numpy()
                    .argsort()[::-1]
                )
                batch = batch[loss_rank.copy()]
                n_reset = max(1, min(self.num_seed_resets, batch.shape[0]))
                batch[:n_reset] = torch.from_numpy(self.get_seed(n_reset)).to(
                    self.device
                )

                if self.damage:
                    self.apply_damage(batch)

        rollout_max_steps = self.get_rollout_max_steps(iteration)
        steps = np.random.randint(self.min_steps, rollout_max_steps)
        if self.half_precision:
            with torch.cuda.amp.autocast():
                out_dict = self.train_func(batch, targets, steps)
        else:
            out_dict = self.train_func(batch, targets, steps)
        out_dict["metrics"]["rollout_steps"] = steps
        out, loss, metrics = out_dict["out"], out_dict["loss"], out_dict["metrics"]

        if (
            self.update_dataset
            and self.use_sample_pool
            and metrics.get("gradient_norm", 0.0) > 0.0
        ):
            self.update_dataset_function(out, indices)
        out_dict["prev_batch"] = batch.detach().cpu().numpy()
        out_dict["post_batch"] = out.detach().cpu().numpy()
        return out_dict
