
## Setup
Run from the project root in a terminal. The supplied `requirements.txt` is the original author's Python 3.14 environment snapshot (not a guaranteed portable lockfile). On macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python simulator.py
python test_submission.py
python test_env.py
```

The lightweight simulator tests and CSV-integrity checks do not require Gymnasium or SB3. `test_env.py` requires them. Model files were saved by Stable-Baselines3 2.9.2, PyTorch 2.15.0, Gymnasium 1.4.0 according to `requirements.txt`.

## Reproduce the saved final evaluation
From the project root, after installing dependencies:

```bash
python final_evaluation.py
```

**Warning:** this historical script writes into `results/final/` and overwrites its CSV and ßplots. Back up that directory first if preserving original outputs. The exact archived final results are included in the ZIP. For an independent replay without overwriting, copy the project to a separate directory first and run the script there. Four policies (random, fixed depth-2, depth-1, curriculum depth-2) are each tested on 500 reset seeds per length for lengths 1–8, with a 30-action time limit. Trained agents use deterministic greedy actions.

## Reproduce training (long running; overwrites old files)
Run in sequence, in a **separate working copy** if you need to preserve the original results:

```bash
python train_improved.py
python train_curriculum_depth2.py
python train_curriculum.py
python train_fixed.py
python train_mixed.py
```

The original `train.py` and `train_shaped.py` are exploratory variants. Depth-3 and mixed continuations did not improve their selected starting checkpoint. `train_curriculum_depth2.py` had a stray pair of backticks in `eval_env = Monitor(...)` in the originally supplied ZIP; this submission fixes that syntax error without changing the intended experiment.

## File guide
- `simulator.py`: facelet representation, permutation transitions, scramble generation, inverse/quarter-turn invariants.
- `cube_gym.py`: 24-color-id observations, 12 actions, sparse reward, episode end, optional shaping.
- `train_*.py`: DQN training schedules, evaluation callbacks, selected checkpoint saves, histories.
- `final_evaluation.py`: model comparison and three plots.
- `test_submission.py`: additional local offline integrity checks.
- `results/*/best_model.zip`: selected models (the test uses best, not final checkpoints).
- `results/*/final_model.zip`: final training weights where available.
- `results/*/evaluations.npz`: timestamped validation returns and episode lengths.
- `results/final/`: existing aggregate 32-row evaluation table and plots.



