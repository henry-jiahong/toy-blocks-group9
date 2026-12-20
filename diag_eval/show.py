"""Print how each diagnostic variant differs from the public evaluation.

    source scripts/sim_env.sh && python diag_eval/show.py [variant.py ...]

Without arguments it checks every variant in this folder. Loading a variant already fails if it differs
from the public evaluation outside its declared factors; this lists the fields that do differ. It builds
configurations only, without a scene, so it takes about half a minute.
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("variants", nargs="*", help="variant files (default: all in diag_eval/)")
args = parser.parse_args()
simulation_app = AppLauncher(headless=True).app

from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402

import simulator.tasks  # noqa: E402, F401
from simulator.tasks.external import resolve_task  # noqa: E402

import factors  # noqa: E402

here = Path(__file__).resolve().parent
helpers = {"factors.py", "show.py"}
files = [Path(v) for v in args.variants] or sorted(p for p in here.glob("*.py") if p.name not in helpers)
for file in files:
    task_id = resolve_task(str(file))
    cfg = load_cfg_from_registry(task_id, "env_cfg_entry_point")
    print(f"\n{file.name}  ({task_id})", flush=True)
    for path, (evaluation, variant) in factors.differences(cfg).items():
        print(f"  {path}: {evaluation} -> {variant}", flush=True)
simulation_app.close()
