# Career Planning dynamics calibration

Tooling for tuning `../dynamics/prompts/main.md`. The held-out Career Planning validation (LLM
judges and the human study) is in [validation/](../../../validation/README.md).

| File | Purpose |
|---|---|
| `dynamics_cases_dev.yaml` | Dev bank: handcrafted single steps, scripted 15-quarter trajectories, sampled agent transitions and trace references |
| `run.sh` | One tuning pass on the dev bank: predict -> sequences -> judge -> report |
| `rollout.py` | Planner agents on the dev initial states -> calibration traces |
| `build_dev_bank.py` | Samples `dev.real_agent` and `dev.trajectory_refs` from those rollouts |
| `checks/` | The checks pipeline and the frozen held-out bank `checks/dynamics_cases_test.yaml`; see [checks/README.md](checks/README.md) |

## Loop

From the repository root (the scripts load `.env`):

```bash
# once, and again at milestones (paid: planner and dynamics calls)
PYTHONPATH=. python environments/career_planning/calibration/rollout.py --dry-run
PYTHONPATH=. python environments/career_planning/calibration/rollout.py
PYTHONPATH=. python environments/career_planning/calibration/build_dev_bank.py

# after each prompt edit (paid: dynamics and judge calls)
bash environments/career_planning/calibration/run.sh
```

Rollouts start from a `dev` bank under `../state_init/` (`DEV_STATE_INIT_DIR` in
`checks/common.py`), kept apart from the benchmark's frozen pool. The release does not ship that bank, so
`rollout.py` exits until one is added there (see the env-builder skill's state initialization
guide); the dev bank's sampled sections are empty for the same reason.

When the prompt is final, freeze it and rerun the benchmark. The held-out bank is frozen; if the prompt
changes after the freeze, the benchmark runs and the held-out checks must both be redone.

Outputs go to `traces/career_planning_calibration/` (not committed).
