"""Summarise rollouts: success rates with intervals, paired comparison, wording, and failure classes.

Each --run is `label=<rollout log>[,<diag dir>]`. The rollout log is outputs/rollout/<timestamp>.jsonl
(or its copy in a results/ record); the diag dir is what `scripts/rollout.py --diag_dir` wrote.

Per run it reports:
- success rate with the Wilson 95% interval;
- success by wording of the task text (blocks named by name or by color);
- with --light-range: success for runs whose light is inside that (intensity, temperature) box or
  outside it, e.g. the range the training data was recorded with;
- with a diag dir: how many blocks ended in the box, which block failed first (the demonstrations move
  green, blue, red in that order), and a class per failed episode:
    stalled        no arm joint moved more than --still_rad in the last 5 s
    still moving   the arm was still moving when the time ran out
  The default of 0.2 rad lies in the gap of the measured values: every successful episode of the first
  eight rollouts is above 0.25 rad, and failed episodes cluster below 0.2 rad or above 0.3 rad.
  plus how many blocks were moved more than --moved_m without ending in the box.

--pair A B compares two runs on the same episodes (same eval file and seed) with McNemar's exact test.

Usage:
    uv run --with matplotlib python scripts/analysis/rollout_report.py \
        --run base@eval=results/<record>/rollout_eval.jsonl,results/<record>/diag_eval \
        --run evalrange@eval=... --pair base@eval evalrange@eval --json out.json --figure out.png
"""

from __future__ import annotations

import argparse
import json
from math import comb, sqrt
from pathlib import Path

ORDER = ("green_block", "blue_block", "red_block")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(centre - half, 0.0), min(centre + half, 1.0))


def rate(k: int, n: int) -> str:
    if n == 0:
        return "-"
    low, high = wilson(k, n)
    return f"{k}/{n} = {k / n:.0%} [{low:.0%}, {high:.0%}]"


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact p-value for the episodes on which exactly one of the two runs succeeded."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load_run(spec: str) -> dict:
    label, paths = spec.split("=", 1)
    log, _, diag = paths.partition(",")
    lines = [json.loads(line) for line in Path(log).read_text().splitlines() if line.strip()]
    header = next(line for line in lines if line.get("type") == "header")
    episodes = {line["episode"]: line for line in lines if line.get("type") == "episode"}
    if diag:
        for line in Path(diag, "episodes.jsonl").read_text().splitlines():
            d = json.loads(line)
            episodes[d["episode"]]["diag"] = d
    return {"label": label, "log": log, "diag": diag or None, "header": header, "episodes": episodes}


def summarise(run: dict, light_range, still_rad: float, moved_m: float) -> dict:
    eps = list(run["episodes"].values())
    ok = [e["status"] == "succeeded" for e in eps]
    out = {
        "label": run["label"],
        "eval_file": run["header"]["eval_file"],
        "seed": run["header"]["seed"],
        "checkpoint": run["header"]["checkpoint"],
        "episodes": len(eps),
        "successes": sum(ok),
        "wilson95": wilson(sum(ok), len(eps)),
        "by_wording": {},
    }
    for form, by_color in (("name", False), ("color", True)):
        subset = [o for e, o in zip(eps, ok) if (" object" in (e.get("instruction") or "")) == by_color]
        out["by_wording"][form] = [sum(subset), len(subset)]
    if light_range:
        i0, i1, t0, t1 = light_range
        inside = []
        for e in eps:
            intensity, temperature = next(iter(e["factors"]["lighting"].values()))
            inside.append(i0 <= intensity <= i1 and t0 <= temperature <= t1)
        out["by_light"] = {
            "inside": [sum(o for o, i in zip(ok, inside) if i), sum(inside)],
            "outside": [sum(o for o, i in zip(ok, inside) if not i), len(inside) - sum(inside)],
        }
    diags = [e["diag"] for e in eps if "diag" in e]
    if diags:
        in_box = [d["objects_in_box"] for d in diags]
        out["objects_in_box"] = {str(k): in_box.count(k) for k in range(len(ORDER) + 1)}
        out["mean_objects_in_box"] = sum(in_box) / len(in_box)
        out["object_in_box_rate"] = {name: sum(d["objects"][name]["in_box"] for d in diags) / len(diags) for name in ORDER}
        failed = [d for d in diags if d["status"] != "succeeded"]
        first_failed = [next(name for name in ORDER if not d["objects"][name]["in_box"]) for d in failed]
        out["first_failed_object"] = {name: first_failed.count(name) for name in ORDER}
        stalled = [d for d in failed if d["arm_joint_range_last_window"] < still_rad]
        out["failure_class"] = {"stalled": len(stalled), "still moving": len(failed) - len(stalled)}
        out["failed_with_displaced_block"] = sum(
            any(o["moved_xy"] > moved_m and not o["in_box"] for o in d["objects"].values()) for d in failed
        )
        out["failed_without_touching_any_block"] = sum(
            all(o["moved_xy"] <= moved_m for o in d["objects"].values()) for d in failed
        )
        done = [d["steps"] / 60 for d in diags if d["status"] == "succeeded"]
        out["mean_success_seconds"] = sum(done) / len(done) if done else None
    return out


def figure(summaries: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [s["label"] for s in summaries]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    rates = [s["successes"] / s["episodes"] for s in summaries]
    lows = [r - s["wilson95"][0] for r, s in zip(rates, summaries)]
    highs = [s["wilson95"][1] - r for r, s in zip(rates, summaries)]
    axes[0].bar(labels, rates, yerr=[lows, highs], capsize=4, color="#4c72b0")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("success rate (Wilson 95%)")
    axes[0].tick_params(axis="x", rotation=20)
    bottom = [0.0] * len(summaries)
    for k, color in zip(range(4), ("#c44e52", "#dd8452", "#ccb974", "#55a868")):
        share = [s.get("objects_in_box", {}).get(str(k), 0) / s["episodes"] for s in summaries]
        axes[1].bar(labels, share, bottom=bottom, color=color, label=f"{k} blocks in box")
        bottom = [b + v for b, v in zip(bottom, share)]
    axes[1].set_ylim(0, 1)
    axes[1].set_ylabel("share of episodes")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="label=<rollout log>[,<diag dir>]")
    ap.add_argument("--pair", nargs=2, action="append", default=[], metavar=("A", "B"))
    ap.add_argument("--light-range", nargs=4, type=float, default=None, metavar=("I_MIN", "I_MAX", "K_MIN", "K_MAX"))
    ap.add_argument("--still_rad", type=float, default=0.2, help="arm joint range below which the arm counts as stalled")
    ap.add_argument("--moved_m", type=float, default=0.02, help="xy displacement above which a block counts as moved")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--figure", type=Path, default=None)
    args = ap.parse_args()

    runs = {r["label"]: r for r in map(load_run, args.run)}
    summaries = [summarise(r, args.light_range, args.still_rad, args.moved_m) for r in runs.values()]
    for s in summaries:
        print(f"\n## {s['label']}  ({s['eval_file']}, seed {s['seed']})")
        print(f"success            {rate(s['successes'], s['episodes'])}")
        for form, (k, n) in s["by_wording"].items():
            print(f"  wording: {form:<6}  {rate(k, n)}")
        for where, (k, n) in s.get("by_light", {}).items():
            print(f"  light {where:<8}   {rate(k, n)}")
        if "objects_in_box" in s:
            print(f"blocks in box      {s['objects_in_box']}  mean {s['mean_objects_in_box']:.2f}")
            print("  per block        " + ", ".join(f"{k} {v:.0%}" for k, v in s["object_in_box_rate"].items()))
            print(f"first failed block {s['first_failed_object']}")
            print(f"failed episodes    {s['failure_class']}; with a displaced block {s['failed_with_displaced_block']},"
                  f" no block touched {s['failed_without_touching_any_block']}")
            if s["mean_success_seconds"] is not None:
                print(f"time to success    {s['mean_success_seconds']:.1f} s on average")

    pairs = []
    for a, b in args.pair:
        ea, eb = runs[a]["episodes"], runs[b]["episodes"]
        shared = sorted(set(ea) & set(eb))
        both = sum(ea[i]["status"] == "succeeded" and eb[i]["status"] == "succeeded" for i in shared)
        only_a = sum(ea[i]["status"] == "succeeded" and eb[i]["status"] != "succeeded" for i in shared)
        only_b = sum(ea[i]["status"] != "succeeded" and eb[i]["status"] == "succeeded" for i in shared)
        p = mcnemar_exact(only_a, only_b)
        pairs.append({"a": a, "b": b, "episodes": len(shared), "both": both, "only_a": only_a, "only_b": only_b,
                      "neither": len(shared) - both - only_a - only_b, "mcnemar_exact_p": p})
        print(f"\n## {a} vs {b} on {len(shared)} shared episodes")
        print(f"both {both}, only {a} {only_a}, only {b} {only_b}, neither {pairs[-1]['neither']}; McNemar exact p = {p:.2g}")

    if args.json:
        args.json.write_text(json.dumps({"runs": summaries, "pairs": pairs}, indent=2) + "\n")
    if args.figure:
        figure(summaries, args.figure)


if __name__ == "__main__":
    main()
