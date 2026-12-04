# nfl_head_coach calibration (development split)

Development material for the dynamics prompt: the authored cases used while building it and the
five replay tenures it was tuned on. Nothing here is a held-out result; the held-out tests are in [`validation/`](../../../validation/README.md)
and must not be used for tuning.

| Part | Cases | Command |
|---|---|---|
| Authored dynamics cases | [`../eval_cases.yaml`](../eval_cases.yaml): 13 smoke, counterfactual, adversarial, trigger-coverage and multi-season trajectory cases with programmatic expectations. It stays at the environment root, where `fuzzy-bench calibrate` and the environment validator look for it. | `run.sh --part cases` |
| Development tenure replay | [`real_world_replay/`](real_world_replay/README.md): five real tenures (Belichick, Reid, Payton, Jackson, Patricia) with their frozen action tapes, blinded openings and recorded runs | `run.sh --part replay` |

```bash
bash environments/nfl_head_coach/calibration/run.sh --dry-run   # no API calls
bash environments/nfl_head_coach/calibration/run.sh             # paid, asks first
```

The paid run uses gpt-5.5 dynamics with `main.md` (about $1.30 for the cases, at most $9.54 for
the replay at the measured $0.053 per simulated season). `JUDGE_MODELS=a,b` adds LLM judges to
the authored cases, and the cases part also writes a human-review queue. Outputs go to
`validation/nfl_head_coach/runs/` (git-ignored) unless `OUT_ROOT` is set.
