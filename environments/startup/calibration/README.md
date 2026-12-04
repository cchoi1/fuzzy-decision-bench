# Startup calibration cases (development split)

`dev_cases.yaml` holds the 39 development calibration checks used while tuning the Startup dynamics prompts:
32 comparison checks (`DV01`-`DV32`: two or three arms of 3 to 6 months that differ in one decision) and
7 outcome checks (`DS01`-`DS07`: scripted sequences of 8 to 18 months), on three fictional companies
(`dev_mm_saas`, `dev_consumer_app`, `dev_ai_dev_tool`). Each arm runs on seeds 0, 1 and 2.

The held-out split (40 checks on four other fictional companies, never used to edit prompts) and all the code
that runs, judges and scores both splits live in [validation/](../../../validation/README.md).

## Case format

- `bases`: compact company descriptions (founders, team, products, customer groups, offers, plan, market, live
  term sheets), expanded into a complete state by `validation/startup/checks/run_checks.py`.
- `cases`: each has `base`, `months`, `arms` (state patches plus per-month `actions` and optional
  `respond_if_offered` rules), `kind` (`ab` or `sequence`), `tags.mechanism`, `checks` (programmatic directional
  checks on the median of seeds, scored by `validation/startup/checks/run_checks.py`), and `expected` (for humans; never
  shown to the judges).

## Running

```bash
python validation/startup/checks/run_checks.py --split dev --out traces/startup_checks/dev_<run>             # paid
python validation/startup/checks/judge.py --split dev --runs traces/startup_checks/dev_<run>                 # paid
```

A live development run costs about the same as the held-out one (`bash validation/startup/validate.sh --run` prints that estimate).
