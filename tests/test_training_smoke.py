"""A few training iterations end to end: build, train, save, reload, evaluate, render.

Run:  python tests/test_training_smoke.py      (about a minute on a GPU)
"""
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402
matplotlib.use("Agg")

import train_nca as tn  # noqa: E402


def test_short_training_run():
    with tempfile.TemporaryDirectory() as tmp:
        summary = tn.run_training(
            "fortress/fortress_wall_gate.nbt", name="smoke", epochs=5, checkpoint_interval=100,
            checkpoint_root=Path(tmp) / "checkpoints", output_root=Path(tmp) / "outputs",
        )
        pt = Path(summary["final_checkpoint"]) / "smoke.pt"
        assert pt.is_file(), pt
        assert Path(summary["comparison_png"]).is_file()
        assert set(summary["eval"]) == {48, 64, 100}
        assert summary["last_train_metrics"]["gradient_norm"] >= 0
        trainer = tn.load_checkpoint(pt)            # reload what was just saved
        assert trainer.num_categories == 7
        tn.evaluate(trainer, steps=(8,), n_seeds=2)


def test_damage_training():
    with tempfile.TemporaryDirectory() as tmp:
        trainer = tn.build_trainer("fortress/fortress_wall_gate.nbt", overrides={"damage": True},
                                   checkpoint_root=Path(tmp))
        assert trainer.name == "fortress_wall_gate_Damage_From_Scratch"
        # each damaged sample gets its own cut, centred on the structure
        full = trainer.dataset.data[:4].clone()
        full[..., trainer.num_categories] = 1.0          # pretend every cell is alive
        before = full.clone()
        trainer.apply_damage(full, num_damaged=2)
        cut = [(full[i] != before[i]).any(-1) for i in range(4)]
        assert not cut[0].any() and not cut[1].any()      # only the last two samples
        assert cut[2].any() and cut[3].any()
        assert (full[2][cut[2]][:, 0] == 1).all()          # damaged cells are air
        trainer.train(epochs=3, batch_size=5, checkpoint_interval=100)
        d = tn.evaluate_damage(trainer, grow_steps=4, regrow_steps=4, n_seeds=2)
        assert set(d) >= {"iou_before", "iou_damaged", "iou_after", "recovered"}


if __name__ == "__main__":
    test_damage_training()
    test_short_training_run()
    print("OK")
