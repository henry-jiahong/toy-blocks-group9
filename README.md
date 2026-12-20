# Toy Blocks Collection: Group 9

Group 9's code for the Toy Blocks Collection task (Entry Level) of the course project, built on the course framework
described below. Our best policy, GR00T N1.5 trained on 100 state-machine demonstrations, succeeds in 199 of 200
episodes of the public evaluation.

| Resource | Link |
|---|---|
| Best policy (no-wait, 199/200) | [HenryLai0517/groot-toy-blocks-no-wait](https://huggingface.co/HenryLai0517/groot-toy-blocks-no-wait) |
| Its training data | [HenryLai0517/toy-blocks-no-wait](https://huggingface.co/datasets/HenryLai0517/toy-blocks-no-wait) |
| Other recordings | [default](https://huggingface.co/datasets/HenryLai0517/toy-blocks-default), [evaluation](https://huggingface.co/datasets/HenryLai0517/toy-blocks-evaluation), [centred-grasp](https://huggingface.co/datasets/HenryLai0517/toy-blocks-centred-grasp), [recovery](https://huggingface.co/datasets/HenryLai0517/toy-blocks-recovery) |

## What we changed

- **State machine** (`packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py`): it grasps
  the bridge at its centre, and each travel move ends when the arm arrives, so the demonstrations no longer wait.
  With `TOY_BLOCKS_CORRECTION=recover` it starts with the hand down beside the bridge and records a recovery.
- **Training** (`scripts/train_tb.py`, the arguments of `lerobot-train` plus a few): `--action_stride=6` trains
  GR00T at 10 Hz on the 60 Hz recordings and stores the stride in the checkpoint; `--episode_frames` trains on
  parts of episodes; the loss goes to TensorBoard.
- **Rollout** (`scripts/rollout.py`): interpolates the 10 Hz targets back to 60 Hz; `--diag_dir` saves per-block
  outcomes and camera frames.
- **Coverage and diagnosis**: our coverage specs (`my_specs/`), evaluation variants that change one factor
  (`diag_eval/`) and the analysis scripts (`scripts/analysis/`, e.g. the paired test in `rollout_report.py`).

## Reproduce the best policy

```bash
# Data: our recording (or record your own with scripts/datagen/generate.py --task eval/toy_blocks_collection_eval.py)
hf download HenryLai0517/toy-blocks-no-wait --repo-type dataset --local-dir datasets/toy-blocks-no-wait

# Train (general environment), about 3.4 h on one RTX PRO 6000
uv run --with tensorboard python scripts/train_tb.py --action_stride=6 \
  --dataset.repo_id=HenryLai0517/toy-blocks-no-wait --dataset.root=datasets/toy-blocks-no-wait \
  --policy.type=groot --policy.device=cuda --policy.push_to_hub=false \
  --batch_size=32 --steps=20000 --save_freq=10000 --num_workers=8 --seed=1000 \
  --output_dir=outputs/train/groot-no-wait --job_name=groot-no-wait

# Evaluate (simulator environment): 200 episodes of the public evaluation
source scripts/sim_env.sh
python scripts/rollout.py --task=eval/toy_blocks_collection_eval.py \
  --policy_type=lerobot-groot --policy_checkpoint_path=outputs/train/groot-no-wait/checkpoints/last/pretrained_model \
  --device=cuda --enable_cameras --headless --eval_rounds=200 --seed=42 --num_envs=16 --policy_action_horizon=8
```

To evaluate our checkpoint instead, download it with
`hf download HenryLai0517/groot-toy-blocks-no-wait --local-dir checkpoints/groot-no-wait` and pass that folder as
`--policy_checkpoint_path`. A rollout is not deterministic: compare two policies on the same episodes.

## Course framework: Robot Learning from Evaluation Feedback

This repository provides a simulation-based learning framework for robot manipulation, covering three pick-and-place tasks. It includes tools for recording demonstrations in Isaac Lab using a provided state machine or keyboard teleoperation, verifying collected datasets, training imitation-learning policies with LeRobot, and evaluating trained policies using a provided rollout script.

> **Platform:** Linux with an NVIDIA GPU. Simulation runs on the host in the
> simulator environment (`make install-sim`, `make launch-sim`), or optionally
> in a Docker container; training and data verification run in the general
> environment.

**Start here: [Getting Started](docs/getting_started.md).** It walks through
the whole pipeline (setup, recording, verification, training, evaluation, and
diagnosis) and links to the detailed guides below.

### Python environments

Two [uv](https://docs.astral.sh/uv/) environments are kept separate, because
Isaac Sim needs older packages (NumPy 1.26, PyTorch 2.7) than training does.

| | General environment | Simulator environment |
|---|---|---|
| Folder | `.venv` | `.venv-sim` (or the Isaac Lab container) |
| Created by | `make install-gen` | `make install-sim` |
| Activated by | `make launch-gen` (a new shell; `exit` leaves it), or `source .venv/bin/activate` | `make launch-sim` (a new shell; `exit` leaves it), or `source scripts/sim_env.sh` |
| Prompt starts with | `general` | `simulator` |
| Used for | `lerobot-train`, `lerobot-dataset-viz`, `scripts/store.py`, `hf`, `make test` | `scripts/datagen/generate.py`, `scripts/teleop.py`, `scripts/rollout.py`: everything that starts Isaac Sim |

`uv run` inside the simulator shell still uses the general environment, and
prints a harmless `VIRTUAL_ENV ... does not match` warning. Setup is described
in [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine).

### Pipeline

| Step | Runs in | Guide |
|---|---|---|
| 0. Set up the machine | General and simulator environment | [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine) |
| 1. Choose a task | – | [Getting Started §4](docs/getting_started.md#4-step-1-choose-a-task) |
| 2. Record demonstrations | Simulator environment | [Data Collection](docs/data_collection.md) |
| 3. Inspect and verify the dataset | General environment | [Dataset Visualizer](docs/lerobot_dataset_visualizer.md), [Data Verification](docs/data_verification.md) |
| 4. Train a policy | General environment | [LeRobot Training](docs/lerobot_training.md) |
| 5. Evaluate the policy | Simulator environment | [Rollout](docs/rollout.md) |
| 6. Diagnose and iterate | General environment | [Getting Started §9](docs/getting_started.md#9-step-6-diagnose-and-iterate) |

### Documentation

| Document | Content |
|---|---|
| [Getting Started](docs/getting_started.md) | End-to-end walkthrough, key terms, setup, repository layout |
| [Data Collection](docs/data_collection.md) | State machine, keyboard teleoperation, adjustable settings, recorder |
| [LeRobot Dataset Visualizer](docs/lerobot_dataset_visualizer.md) | Inspecting recorded episodes |
| [Data Verification](docs/data_verification.md) | The verification store and the three generalization axes: writing specs, verifying, comparing rollouts, querying with SPARQL |
| [Object Poses: Object Position](docs/object_pose.md) | Axis Object Poses: where the objects start |
| [Image Augmentations: Lighting](docs/image_augmentation.md) | Axis Image Augmentations: light intensity and color temperature |
| [Object Properties: Referencing Objects by Color](docs/object_property.md) | Axis Object Properties: how the task text names the objects |
| [LeRobot Training](docs/lerobot_training.md) | Training flags, multi-GPU, checkpoint layout |
| [Rollout](docs/rollout.md) | Rollout flags, eval files, policy input and output contract |
| [Adding a New Task](docs/adding_new_task.md) | Writing and registering a self-defined task |

### License

MIT — see [LICENSE](LICENSE).
