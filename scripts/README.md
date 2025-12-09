# Scripts

This folder provides stable entrypoints while keeping implementation in `src/`.

- `generate_report.py`: wraps `src/generate_report.py`.
  - Example:
    - `C:/ProgramData/anaconda3/python.exe scripts/generate_report.py --results results --out results/summary_report.html`
- `rl_stress.py`: wraps `src/run_rl_stress.py`.
  - Example:
    - `C:/ProgramData/anaconda3/python.exe scripts/rl_stress.py --csv data/futures/AU2201.csv --timesteps 200000 --n_steps 16384 --batch_size 4096 --preset gpu-1dcnn --n_envs 1`
- `rl_short.py`: wraps `src/run_one_rl_short.py`.
  - Example:
    - `C:/ProgramData/anaconda3/python.exe scripts/rl_short.py`

Rationale: keep source code under `src/` and provide organized, stable CLI under `scripts/` without breaking existing paths.
