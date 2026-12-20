"""Export training curves from the TensorBoard events that scripts/train_tb.py writes.

Usage:
    uv run --with tensorboard --with matplotlib python scripts/analysis/export_loss.py \
        --run base=outputs/train/henry-groot-base --run evalrange=outputs/train/henry-groot-evalrange \
        --out results/<record>/figures/loss.png [--csv results/<record>/loss.csv]

Each --run is `label=<training output dir>[,<tag>]` (the folder that contains tb/). The figure shows the
loss on a log scale and the learning rate; --csv writes step, loss and learning rate of every run. <tag>
is the TensorBoard scalar to read instead of `loss`: a run trained with --flare_weight logs the sum of both
losses as `loss` and the part that other runs call loss as `flow_loss`.

The logged loss is that of the single batch at each logging step, so it is noisy. The figure shows it
faintly and draws its mean over --window logging steps on top.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def scalars(run_dir: Path, tag: str) -> tuple[list[int], list[float]]:
    acc = EventAccumulator(str(run_dir / "tb"), size_guidance={"scalars": 0})
    acc.Reload()
    if tag not in acc.Tags()["scalars"]:
        return [], []
    events = acc.Scalars(tag)
    return [e.step for e in events], [e.value for e in events]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=<training output dir>[,<tag>]")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--window", type=int, default=5, help="logging steps averaged for the solid line")
    args = ap.parse_args()

    fig, (ax_loss, ax_lr) = plt.subplots(2, 1, figsize=(7, 5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    rows = []
    for spec in args.run:
        label, path = spec.split("=", 1)
        path, _, tag = path.partition(",")
        steps, loss = scalars(Path(path), f"train/{tag or 'loss'}")
        lr_steps, lr = scalars(Path(path), "train/lr")
        (raw,) = ax_loss.plot(steps, loss, linewidth=0.8, alpha=0.3)
        w = max(min(args.window, len(loss)), 1)
        mean = [sum(loss[max(i - w + 1, 0) : i + 1]) / len(loss[max(i - w + 1, 0) : i + 1]) for i in range(len(loss))]
        name = f"{label} (mean of last {w}: {mean[-1]:.4f})" if loss else label
        ax_loss.plot(steps, mean, label=name, linewidth=1.4, color=raw.get_color())
        ax_lr.plot(lr_steps, lr, linewidth=1.2, color=raw.get_color())
        lr_at = dict(zip(lr_steps, lr))
        rows += [(label, s, v, lr_at.get(s, "")) for s, v in zip(steps, loss)]
    ax_loss.set_yscale("log")
    ax_loss.set_ylabel("training loss")
    ax_loss.grid(alpha=0.3, which="both")
    ax_loss.legend(fontsize=8)
    ax_lr.set_ylabel("learning rate")
    ax_lr.set_xlabel("training step")
    ax_lr.grid(alpha=0.3)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["run", "step", "loss", "lr"])
            writer.writerows(rows)
    print(f"wrote {args.out}" + (f" and {args.csv}" if args.csv else ""))


if __name__ == "__main__":
    main()
