"""Contact sheets from the front-camera frames that `scripts/rollout.py --diag_dir` saves.

    strip   one episode over time (frames/epNNN_tSSs.jpg plus its last frame), left to right
    finals  the last frame of several episodes in a grid, with a green or red border for success or failure
    moments several episodes (rows) at the same moments (columns), from a rollout that saved frames often
            (--diag_frame_period_s below 1) and, for another camera, with --diag_extra_cameras

Usage:
    uv run python scripts/analysis/frame_sheet.py strip  --diag outputs/rollout_diag/<run> --episode 0 --out strip.jpg
    uv run python scripts/analysis/frame_sheet.py finals --diag outputs/rollout_diag/<run> --episodes 0-15 --out finals.jpg
    uv run python scripts/analysis/frame_sheet.py moments --diag outputs/rollout_diag/<run> --episodes 0,5,3 \
        --times 4,5,5.6,6 --camera wrist --out moments.jpg
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw


def label(image: Image.Image, text: str) -> Image.Image:
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, 8 + 7 * len(text), 16], fill=(0, 0, 0))
    draw.text((4, 2), text, fill=(255, 255, 255))
    return image


def sheet(images: list[Image.Image], columns: int, scale: float) -> Image.Image:
    w, h = (int(images[0].width * scale), int(images[0].height * scale))
    rows = (len(images) + columns - 1) // columns
    out = Image.new("RGB", (columns * w, rows * h), (255, 255, 255))
    for i, image in enumerate(images):
        out.paste(image.resize((w, h)), ((i % columns) * w, (i // columns) * h))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["strip", "finals", "moments"])
    ap.add_argument("--diag", type=Path, required=True)
    ap.add_argument("--episode", type=int, default=0, help="strip: the episode to show")
    ap.add_argument("--every", type=int, default=2, help="strip: keep every n-th saved frame")
    ap.add_argument("--episodes", type=str, default="0-15", help="finals: first-last episode index; moments: a list")
    ap.add_argument("--times", type=str, default=None, help="moments: seconds from the start, comma-separated")
    ap.add_argument("--camera", type=str, default="front", help="moments: front, or a camera saved with --diag_extra_cameras")
    ap.add_argument("--columns", type=int, default=None)
    ap.add_argument("--scale", type=float, default=0.5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    frames = args.diag / "frames"
    status = {}
    for line in (args.diag / "episodes.jsonl").read_text().splitlines():
        d = json.loads(line)
        status[d["episode"]] = d
    images = []
    if args.mode == "strip":
        def seconds(path: Path) -> int:
            return int(re.search(r"_t(\d+)s", path.name).group(1))

        timed = sorted(frames.glob(f"ep{args.episode:03d}_t*s.jpg"), key=seconds)
        for path in timed[:: args.every]:
            images.append(label(Image.open(path).convert("RGB"), f"{seconds(path)} s"))
        d = status[args.episode]
        images.append(label(Image.open(frames / f"ep{args.episode:03d}_final.jpg").convert("RGB"), f"end {d['steps'] / 60:.0f} s: {d['status']}"))
        columns = args.columns or len(images)
    elif args.mode == "moments":
        period = min(int(m.group(1)) for path in frames.glob("ep000_step*.jpg") if (m := re.search(r"_step(\d+)", path.name)) and int(m.group(1)))
        suffix = "" if args.camera == "front" else f"_{args.camera}"
        times = [float(t) for t in args.times.split(",")]
        for episode in (int(e) for e in args.episodes.split(",")):
            for i, t in enumerate(times):
                step = round(t * 60 / period) * period
                image = Image.open(frames / f"ep{episode:03d}_step{step:04d}{suffix}.jpg").convert("RGB")
                images.append(label(image, (f"ep {episode} {status[episode]['status']}  " if i == 0 else "") + f"{t:g} s"))
        columns = args.columns or len(times)
    else:
        first, last = (int(v) for v in args.episodes.split("-"))
        for episode in range(first, last + 1):
            d = status[episode]
            image = Image.open(frames / f"ep{episode:03d}_final.jpg").convert("RGB")
            color = (40, 170, 70) if d["status"] == "succeeded" else (210, 50, 50)
            ImageDraw.Draw(image).rectangle([0, 0, image.width - 1, image.height - 1], outline=color, width=10)
            in_box = d["objects_in_box"]
            images.append(label(image, f"ep {episode}: {d['status']}" + (f", {in_box} in box" if in_box is not None else "")))
        columns = args.columns or 4
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet(images, columns, args.scale).save(args.out, quality=88)
    print(f"wrote {args.out} ({len(images)} frames)")


if __name__ == "__main__":
    main()
