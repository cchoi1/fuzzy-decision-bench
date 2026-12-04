# Validation

Run from the repository root. With no flag a script makes no API calls. `--run` makes paid API calls; it prints a
cost estimate and asks before it starts.

```bash
bash validation/validate.sh <env> [--stage STAGE]... [--run]
```

## career_planning

```bash
bash validation/career_planning/validate.sh --run    # LLM judges on the human-study items (needs the study inputs in human/)
```

The rating page is `validation/career_planning/human/study/index.html`.

## nfl_head_coach

```bash
bash validation/nfl_head_coach/validate.sh                          # score the recorded replay runs
bash validation/nfl_head_coach/validate.sh --run                    # held-out checks and replays
bash validation/nfl_head_coach/validate.sh --stage replay --run     # replays only
python -m validation.nfl_head_coach.checks.run plan                 # checks cost estimate
python -m validation.nfl_head_coach.replay.run plan                 # replay cost estimate
```

## startup

```bash
bash validation/startup/validate.sh                                 # score the recorded replay runs
bash validation/startup/validate.sh --run                           # held-out checks, judges and test replays
bash validation/startup/validate.sh --stage comparison --stage outcome --stage judge --run
bash validation/startup/validate.sh --stage replay --run
python validation/startup/replay/run.py --company cursor --out traces/startup_replay/test
python validation/startup/replay/score.py --traces ROOT --out DIR    # ROOT holds test/, dev/, shutdown/
python validation/startup/checks/score.py --stage judge --results DIR/checks/judge --splits heldout
```

## yc_bench

```bash
bash validation/yc_bench/validate.sh --run                          # 8 models x seeds 1-3, then scoring
bash validation/yc_bench/validate.sh                                # score a local sweep in traces/yc_bench
python validation/yc_bench/score.py --traces traces/yc_bench
```
