"""Build the interactive results page: docs/index.html.

Every model listed in viewer/models.yaml is evaluated, rendered and embedded in one HTML
file in which the NCA runs live in the browser (three.js, no server, no Minecraft). The
comparison images are written next to it, to images/<model id>.jpg.
Pick a model from the list, watch it grow from one seed cell, damage it with a click
and watch it regrow, or put it next to the original structure.

    python export_viewer.py                      # all models in viewer/models.yaml
    python export_viewer.py --out my_page.html   # somewhere else
    python export_viewer.py --skip-images        # faster: no matplotlib renders

To add a model, add an entry to viewer/models.yaml (checkpoint = path of its .pt file,
with the YAML config saved next to it) and run this script again.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml

import train_nca as tn
from artefact_nca.utils.nbt_loader import block_names

REPO_ROOT = Path(__file__).resolve().parent
VIEWER_DIR = REPO_ROOT / "viewer"
MANIFEST = VIEWER_DIR / "models.yaml"
DEFAULT_OUT = REPO_ROOT / "docs" / "index.html"
EVAL_STEPS = (48, 64, 100)


def _b64(a: np.ndarray, dtype) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode("ascii")


def model_to_json(trainer) -> Dict[str, Any]:
    """Weights and sizes the JavaScript NCA (viewer/nca.js) needs."""
    m = trainer.model
    sd = {k: v.detach().float().cpu().numpy() for k, v in m.state_dict().items()}
    convs = [mod for mod in m.update_network.out if isinstance(mod, torch.nn.Conv3d)]
    layers = []
    for i, conv in enumerate(convs):
        prefix = "update_network.out.{}".format(list(m.update_network.out).index(conv))
        w = sd[prefix + ".weight"].reshape(conv.out_channels, conv.in_channels)
        b = sd.get(prefix + ".bias")
        layers.append({
            "n_in": conv.in_channels,
            "n_out": conv.out_channels,
            "w": _b64(w, "<f4"),
            "b": None if b is None else _b64(b, "<f4"),
        })
    d, h, w = trainer.dataset.targets.shape[1:]
    return {
        "D": int(d), "H": int(h), "W": int(w),
        "C": int(m.num_channels),
        "ncat": int(trainer.num_categories),
        "fire": float(m.cell_fire_rate),
        "threshold": float(m.alpha_living_threshold),
        "perception": _b64(sd["perception_net.conv1.weight"].reshape(m.num_channels * 3, 27), "<f4"),
        "layers": layers,
    }


def palette(names, colour_table):
    def fallback(name):  # stable colour for a block missing from the table
        rng = np.random.RandomState(sum(map(ord, name)))
        return "#%02x%02x%02x" % tuple(int(v) for v in rng.randint(60, 220, 3))
    return ["#000000"] + [colour_table.get(n) or fallback(n) for n in names[1:]]


def render_image(trainer, title: str, steps: int = 64) -> str:
    """Target vs grown structure as a base64 JPEG (data URI)."""
    import matplotlib.pyplot as plt
    from PIL import Image

    fig = tn.render_comparison(trainer, steps=steps, title=title)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=72, bbox_inches="tight", pad_inches=0.1)
    plt.close(fig)
    img = Image.open(buf).convert("RGB")
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=82, optimize=True)
    return out.getvalue()


def export_entry(entry: Dict[str, Any], colour_table, images_dir: Path, with_image: bool, device_id: int):
    ckpt = REPO_ROOT / entry["checkpoint"]
    print("-", entry["id"], ":", ckpt.relative_to(REPO_ROOT), flush=True)
    trainer = tn.load_checkpoint(ckpt, device_id=device_id)
    results = tn.evaluate(trainer, steps=EVAL_STEPS)
    damage_test = tn.evaluate_damage(trainer)
    print(tn.format_eval(results) + "\n" + tn.format_damage(damage_test), flush=True)
    names = block_names(trainer.dataset.target_unique_val_dict)
    target = trainer.dataset.targets[0].cpu().numpy()  # [d, h, w]
    out = {k: entry.get(k) for k in ("id", "title", "status", "trained", "summary", "details")}
    out["damage_trained"] = bool(trainer.damage)
    out.update({
        "target_name": Path(str(trainer.nbt_path)).stem,
        "model_size": "{} hidden channels, update net {}".format(
            trainer.num_hidden_channels, list(trainer.model.update_net_channel_dims)),
        "n_params": int(sum(p.numel() for p in trainer.model.parameters())),
        "target_blocks": int((target > 0).sum()),
        "eval": {str(k): {kk: v[kk] for kk in ("iou", "iou_std", "class_acc", "fill_ratio", "dead")}
                 for k, v in results.items()},
        "n_seeds": len(next(iter(results.values()))["per_seed_iou"]),
        "damage_test": damage_test,
        "labels": names,
        "colours": palette(names, colour_table),
        "paperColours": ["#000000"] + [trainer.dataset.target_color_dict[str(i)] for i in range(1, len(names))],
        "target": _b64(target.reshape(-1), "u1"),
        "model": model_to_json(trainer),
    })
    if with_image:
        jpg = render_image(trainer, entry["title"])
        images_dir.mkdir(parents=True, exist_ok=True)
        (images_dir / "{}.jpg".format(entry["id"])).write_bytes(jpg)
        out["image"] = "images/{}.jpg".format(entry["id"])  # relative to the page
    del trainer
    return out


def build(manifest=MANIFEST, out_path=DEFAULT_OUT, with_images=True, device_id=0):
    import matplotlib
    matplotlib.use("Agg")
    entries = yaml.safe_load(Path(manifest).read_text())["models"]
    colour_table = json.loads((VIEWER_DIR / "block_colours.json").read_text())
    out_path = Path(out_path)
    models = [export_entry(e, colour_table, out_path.parent / "images", with_images, device_id)
              for e in entries]
    page = (VIEWER_DIR / "template.html").read_text()
    # One model per line, so the file can be navigated; "</" is escaped so the data
    # cannot close its <script> tag.
    data = ('{"models":[\n'
            + ",\n".join(json.dumps(m, separators=(",", ":")) for m in models)
            + "\n]}").replace("</", "<\\/")
    page = page.replace("/*__NCA_CORE__*/", (VIEWER_DIR / "nca.js").read_text())
    page = page.replace("__MODELS_JSON__", data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(page)
    print("Wrote {} ({:.0f} KB, {} models)".format(out_path, out_path.stat().st_size / 1024, len(models)))
    return out_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--skip-images", action="store_true", help="do not render the comparison images")
    ap.add_argument("--device-id", type=int, default=0)
    args = ap.parse_args()
    build(args.manifest, args.out, with_images=not args.skip_images, device_id=args.device_id)


if __name__ == "__main__":
    main()
