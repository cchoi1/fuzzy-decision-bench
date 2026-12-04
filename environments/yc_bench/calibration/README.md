# YC-Bench dynamics calibration

Authored smoke and adversarial checks for the YC-Bench dynamics, run through the shared harness
(`fuzzy-bench calibrate`). These are development checks; the held-out validation is in
[validation/](../../../validation/README.md).

| File | Purpose |
|---|---|
| `eval_cases.yaml` | Smoke and adversarial cases (command-batch validity, time advance rules) |
| `run.sh` | Runs them and writes `results.json`, `report.md` and `human_review.json` |

```bash
DYNAMICS_MODE=noop bash environments/yc_bench/calibration/run.sh   # free
bash environments/yc_bench/calibration/run.sh                      # GPT-5.5 dynamics (paid)
JUDGE_MODELS=<model>,<model> bash environments/yc_bench/calibration/run.sh   # adds LLM judges
```

Outputs go to `traces/yc_bench_calibration/<timestamp>/` (`OUT_ROOT` overrides). The same cases
run directly with
`fuzzy-bench calibrate --env yc_bench --cases environments/yc_bench/calibration/eval_cases.yaml --save <path>`.
