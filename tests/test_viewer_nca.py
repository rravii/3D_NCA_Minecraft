"""The JavaScript NCA in viewer/nca.js must compute the same update as the PyTorch model.

Needs Node.js (skipped without it). Run:  python tests/test_viewer_nca.py
"""
import base64
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import train_nca as tn  # noqa: E402
from export_viewer import model_to_json  # noqa: E402

CHECKPOINT = REPO / "trained_models/2026-12-11_fortress_wall_gate/fortress_wall_gate_From_Scratch.pt"

NODE_SCRIPT = r"""
const fs = require("fs");
const { makeNCA } = require(process.argv[2]);
const job = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const f32 = s => { const b = Buffer.from(s, "base64");          // copy out of Node's shared pool
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const M = job.model;
const model = { C: M.C, ncat: M.ncat, threshold: M.threshold, perception: f32(M.perception),
  layers: M.layers.map(l => ({ n_in: l.n_in, n_out: l.n_out, w: f32(l.w), b: l.b ? f32(l.b) : null })) };
const nca = makeNCA(model, M.D, M.H, M.W);
const x = f32(job.state);
for (let i = 0; i < job.steps; i++) nca.step(x, 1.0, Math.random);   // fire rate 1: no randomness
process.stdout.write(Buffer.from(x.buffer).toString("base64"));
"""


def _node():
    return shutil.which("node")


def _js_steps(trainer, state: np.ndarray, steps: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as tmp:
        job = Path(tmp) / "job.json"
        script = Path(tmp) / "run.js"
        job.write_text(json.dumps({
            "model": model_to_json(trainer),
            "state": base64.b64encode(state.astype("<f4").tobytes()).decode(),
            "steps": steps,
        }))
        script.write_text(NODE_SCRIPT)
        out = subprocess.run([_node(), str(script), str(REPO / "viewer" / "nca.js"), str(job)],
                             check=True, capture_output=True, text=True).stdout
    return np.frombuffer(base64.b64decode(out), dtype="<f4").reshape(state.shape)


@torch.no_grad()
def test_js_matches_pytorch():
    if not _node():
        print("SKIP: node not found")
        return
    trainer = tn.load_checkpoint(CHECKPOINT)
    trainer.model.cpu().device = torch.device("cpu")
    tn.set_random_seed(0)
    x = torch.from_numpy(trainer.get_seed(1)).float()
    x = trainer.model(x, steps=30)                     # a half-grown structure, normal random updates
    start = x[0].numpy().copy()                        # [d, h, w, c]

    trainer.model.cell_fire_rate = 1.0                 # every cell updates: deterministic
    for steps in (1, 10):
        want = trainer.model(x, steps=steps)[0].numpy()
        got = _js_steps(trainer, start, steps)
        K = trainer.num_categories
        same_blocks = (want[..., :K].argmax(-1) == got[..., :K].argmax(-1)).mean()
        diff = np.abs(want - got).max()
        print("{:>2} step(s): max |difference| {:.2e}, same block in {:.4%} of cells".format(steps, diff, same_blocks))
        assert diff < 1e-3, diff
        assert same_blocks == 1.0


if __name__ == "__main__":
    test_js_matches_pytorch()
    print("OK")
