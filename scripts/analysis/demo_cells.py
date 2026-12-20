"""Relate a rollout's outcome, block by block, to how many demonstrations start in the same position cell.

For policies trained on a part of a recording. The cells are those of the position requirement
(my_specs/object_pose.ttl: one area per block, a grid over it). Each --run is
`label=<episodes>=<diag dir>`: <episodes> are the demonstrations the policy was trained on (`all`,
`every:<n>` for 0, n, 2n, ..., or a comma-separated list), <diag dir> is what `scripts/rollout.py --diag_dir`
wrote.

Per run it reports
- success and the first block left out of the box (the demonstrations collect bridge, cylinder, triangle
  in that order);
- per block, how often it is collected in the episodes that get to it (every earlier block in the box):
  in total, by the number of demonstrations in its start cell, by grid column (start x), and by distance
  to the nearest demonstration start; with Fisher's exact test for cells with against without a
  demonstration;
- for the first block: when it reaches the box (within --first_try_s, or later, i.e. after another
  attempt), and what happens in the episodes that miss it.

Usage:
    uv run python scripts/analysis/demo_cells.py --dataset ~/physai-local/datasets/physai/toy-henry-fsmfix \
        --run "one per cell=3,20,37,41,45,53,66,75,86=outputs/rollout_diag/henry-groot-cover9__eval" \
        --run "25, every fourth=every:4=outputs/rollout_diag/sean-groot-fsmfix25__eval" \
        --json results/<record>/demo_cells.json > results/<record>/demo_cells.txt
"""

from __future__ import annotations

import argparse
import json
import re
from decimal import Decimal
from math import comb, floor
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ("green_block", "blue_block", "red_block")
NAME = {"green_block": "bridge", "blue_block": "cylinder", "red_block": "triangle"}
REPO = Path(__file__).resolve().parents[2]


def read_spec(path: Path) -> tuple[dict[str, tuple[str, str, str, str]], int, int]:
    text = path.read_text()
    areas = {
        m[1]: m.groups()[1:]  # kept as text, so that cell edges are exact
        for m in re.finditer(
            r"spec:(\w+)_area a cp:AreaConfiguration.*?cp:areaXMin ([\d.]+) ; cp:areaXMax ([\d.]+) ;"
            r"\s*cp:areaYMin ([\d.]+) ; cp:areaYMax ([\d.]+)", text, re.S)
    }
    (nx,) = set(re.findall(r"cp:numCellW (\d+)", text))
    (ny,) = set(re.findall(r"cp:numCellH (\d+)", text))
    return areas, int(nx), int(ny)


def lattice_index(v: Decimal, lo: Decimal, hi: Decimal, n: int) -> int:
    """The verification tool's cell rule: [edge i, edge i+1), with the upper end of the area in the last cell."""
    if v == hi:
        return n - 1
    edge = lambda i: hi if i == n else lo + i * (hi - lo) / n  # noqa: E731
    i = floor((v - lo) * n / (hi - lo))
    while v < edge(i):
        i -= 1
    while v >= edge(i + 1):
        i += 1
    return i


def cell(xy, area, nx: int, ny: int) -> tuple[int, int] | None:
    """Grid cell of a start, columns along x and rows along y; None outside the area."""
    x0, x1, y0, y1 = (Decimal(str(v)) for v in area)
    i = lattice_index(Decimal(str(float(xy[0]))), x0, x1, nx)
    j = lattice_index(Decimal(str(float(xy[1]))), y0, y1, ny)
    return (i, j) if 0 <= i < nx and 0 <= j < ny else None


def fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test of the table [[a, b], [c, d]]."""
    row, col, n = a + b, a + c, a + b + c + d
    prob = lambda k: comb(col, k) * comb(n - col, row - k) / comb(n, row)  # noqa: E731
    observed = prob(a)
    return min(1.0, sum(p for k in range(max(0, row - (n - col)), min(row, col) + 1) if (p := prob(k)) <= observed * (1 + 1e-9)))


def parse_episodes(spec: str, total: int) -> list[int]:
    if spec == "all":
        return list(range(total))
    if spec.startswith("every:"):
        return list(range(0, total, int(spec.split(":")[1])))
    return [int(e) for e in spec.split(",")]


def share(k: int, n: int) -> str:
    return f"{k}/{n}" + (f" = {100 * k / n:.0f}%" if n else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, type=Path, help="the whole recording the parts were taken from")
    ap.add_argument("--spec", type=Path, default=REPO / "my_specs" / "object_pose.ttl")
    ap.add_argument("--run", action="append", required=True, metavar="LABEL=EPISODES=DIAG_DIR")
    ap.add_argument("--first_try_s", type=float, default=15.0, help="the first block reaches the box by then on a first try")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    areas, nx, ny = read_spec(args.spec)
    columns = ["frame_index", "episode_index"] + [f"object_position.{b}" for b in ORDER]
    files = sorted((args.dataset.expanduser() / "data").rglob("*.parquet"))
    first = pd.concat([pd.read_parquet(f, columns=columns, filters=[("frame_index", "==", 0)]) for f in files])
    first = first.sort_values("episode_index").reset_index(drop=True)
    starts = {b: np.stack(first[f"object_position.{b}"].to_numpy())[:, :2].astype(float) for b in ORDER}
    out = {}

    for spec in args.run:
        label, episodes_spec, diag = spec.split("=", 2)
        demos = parse_episodes(episodes_spec, len(first))
        episodes = sorted((json.loads(line) for line in Path(diag, "episodes.jsonl").read_text().splitlines() if line.strip()),
                          key=lambda r: r["episode"])
        succeeded = sum(r["status"] == "succeeded" for r in episodes)
        first_failed = {NAME[b]: 0 for b in ORDER}
        for r in episodes:
            if r["status"] != "succeeded":
                first_failed[NAME[next(b for b in ORDER if not r["objects"][b]["in_box"])]] += 1
        shown = episodes_spec if len(episodes_spec) < 40 else f"{len(demos)} episodes"
        print(f"\n## {label}  ({len(demos)} demonstrations: {shown}; {diag})")
        print(f"success {share(succeeded, len(episodes))}; first block left out: "
              + ", ".join(f"{k} {v}" for k, v in first_failed.items()))
        result = {"demonstrations": demos, "episodes": len(episodes), "succeeded": succeeded, "first_failed": first_failed,
                  "blocks": {}}

        for k, block in enumerate(ORDER):
            count = np.zeros((nx, ny), dtype=int)
            for e in demos:
                c = cell(starts[block][e], areas[block], nx, ny)
                if c is not None:
                    count[c] += 1
            reached = np.array([all(r["objects"][p]["in_box"] for p in ORDER[:k]) for r in episodes])
            got = np.array([r["objects"][block]["in_box"] for r in episodes])
            cells = [cell(r["objects"][block]["start"][:2], areas[block], nx, ny) for r in episodes]
            in_cell = np.array([count[c] if c is not None else -1 for c in cells])
            column = np.array([c[0] if c is not None else -1 for c in cells])
            near = np.array([np.linalg.norm(starts[block][demos] - np.array(r["objects"][block]["start"][:2]), axis=1).min() * 100
                             for r in episodes])
            tally = lambda mask: (int(got[mask & reached].sum()), int((mask & reached).sum()))  # noqa: E731
            by_count = {name: tally(mask) for name, mask in
                        [("0", in_cell == 0), ("1", in_cell == 1), ("2", in_cell == 2), ("3+", in_cell >= 3)]}
            by_column = [tally(column == i) for i in range(nx)]
            by_distance = {f"{lo}-{hi} cm": tally((near >= lo) & (near < hi)) for lo, hi in
                           [(0, 0.5), (0.5, 1), (1, 1.5), (1.5, 2.5), (2.5, 99)]}
            total = tally(np.ones(len(episodes), dtype=bool))
            with_demo, empty = tally(in_cell >= 1), by_count["0"]
            p = fisher(with_demo[0], with_demo[1] - with_demo[0], empty[0], empty[1] - empty[0]) if with_demo[1] and empty[1] else None
            print(f"{NAME[block]}: collected when the arm gets to it {share(*total)}")
            print(f"  demonstrations per cell (rows: x low to high; in a row: y low to high): {count.tolist()}")
            print("  by demonstrations in the start cell: " + "; ".join(f"{n}: {share(*v)}" for n, v in by_count.items() if v[1])
                  + (f"; with against without a demonstration: Fisher p = {p:.2g}" if p is not None else ""))
            print("  by start column, x low to high: " + "; ".join(share(*v) for v in by_column)
                  + f"   (demonstrations per column: {count.sum(axis=1).tolist()})")
            print("  by distance to the nearest demonstration start: " + "; ".join(f"{n}: {share(*v)}" for n, v in by_distance.items() if v[1]))
            result["blocks"][NAME[block]] = {
                "demonstrations_per_cell": count.tolist(), "collected_when_reached": total, "by_demonstrations_in_cell": by_count,
                "by_column": by_column, "by_distance_cm": by_distance, "fisher_with_against_without": p,
            }

        lead = ORDER[0]
        in_time = [r["objects"][lead]["first_in_box_step"] / 60 for r in episodes if r["objects"][lead]["in_box"]]
        missed = [r for r in episodes if not r["objects"][lead]["in_box"]]
        early = sum(t <= args.first_try_s for t in in_time)
        print(f"{NAME[lead]} in the box within {args.first_try_s:g} s: {early}; later: {len(in_time) - early}; never: {len(missed)}")
        after = {"episodes": len(missed)}
        if missed:
            moved = np.array([r["objects"][lead]["moved_xy"] * 100 for r in missed])
            after.update(
                others_collected={NAME[b]: sum(r["objects"][b]["in_box"] for r in missed) for b in ORDER[1:]},
                moved_cm_median=round(float(np.median(moved)), 1), moved_under_2cm=int((moved < 2).sum()),
                moved_2_to_10cm=int(((moved >= 2) & (moved < 10)).sum()), moved_over_10cm=int((moved >= 10).sum()),
                arm_stopped=sum(r["arm_joint_range_last_window"] < 0.2 for r in missed),
            )
            print(f"  when the {NAME[lead]} is never collected ({len(missed)} episodes): " + ", ".join(
                f"{k} collected in {v}" for k, v in after["others_collected"].items())
                + f"; the {NAME[lead]} was moved {after['moved_cm_median']} cm at the median"
                f" (under 2 cm: {after['moved_under_2cm']}, 2 to 10 cm: {after['moved_2_to_10cm']}, more: {after['moved_over_10cm']});"
                f" arm stopped at the end: {after['arm_stopped']}")
        result["first_block"] = {"in_box_within_first_try_s": early, "later": len(in_time) - early, "missed": after}
        out[label] = result

    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
