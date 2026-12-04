# Career Planning dynamics checks

One pipeline, two banks:

| Split | Purpose | Case file | Entry point |
|---|---|---|---|
| dev | Tune `dynamics/prompts/main.md` | `../dynamics_cases_dev.yaml` | `bash environments/career_planning/calibration/run.sh` |
| test | Check the frozen dynamics | `dynamics_cases_test.yaml` (frozen) | `SPLIT=test bash environments/career_planning/calibration/checks/pipeline.sh` |

The 53 `test.handcrafted` cases are the same states
and actions as the dev bank's `handcrafted_comprehensive` suite, so only the 12 scripted
trajectories are disjoint from dev. The manifest profile `human-fidelity-sequences` rolls nine of
those trajectories with `sequences.py`.

## Layout

```
pipeline.sh          predict -> sequences -> judge -> report for SPLIT=dev|test
common.py            paths, case file per split, model defaults, planners, helpers
predict.py           current prompt on every single-step case of a split -> predictions.json
sequences.py         rolls scripted trajectories with the real dynamics -> sequences/<id>.json + checks
judge.py             judge panel on predictions and trajectories -> labels/<judge>.json (cached)
report.py            rates, agreement, expected-decision checks -> report.md, results.json
sampling.py          transitions per bucket per rollout trace, trajectory refs, stratified subset
check_cases.py       every case's state and action vs the current env, no API calls
judge_prompts/       judge_step.md, judge_trajectory.md
dynamics_cases_test.yaml  the held-out bank (frozen)
```

## The banks

```
dynamics_cases_<split>.yaml
  <split>:
    handcrafted       hand-written single-step cases (edit by hand)
    trajectories      hand-scripted 15-quarter sequences (edit by hand)
    real_agent        sampled agent transitions (dev only: build_dev_bank.py)
    trajectory_refs   representative rollout traces (dev only: build_dev_bank.py)
```

Buckets: early Q1–4, mid Q5–8, late Q9–12, terminal Q13–15. A transition is the state before the
step, the agent's action, and the quarter. Agent trajectories are closed-loop and can't be replayed
from their actions, so they are stored as references to trace files. Contrast cases share a
`tags.pair` and differ by `tags.arm` (ids end in `__A`, `__B`, ...). A scripted trajectory may list
`respond_if_offered: [{step, match, action}]`: responses (such as accepting an admit) that the
sequence runner applies only if a matching offer exists at that quarter.

After editing a bank by hand (no API calls):
`PYTHONPATH=. python environments/career_planning/calibration/checks/check_cases.py --split dev|test`.
Under no-op dynamics `seq_paper_startup_founder` (test) and `seq_startup_rise_neglect_winddown`
(dev) report an invalid Q6 action, because only LLM dynamics creates the venture they work on.
`predict.py` and `sequences.py` also take `--dynamics-mode noop` for an offline dry run.

## Running

`pipeline.sh` loads `.env` and sets `PYTHONPATH`. Variables: `SPLIT`, `DYNAMICS_MODE`
(`llm`|`noop`), `DYNAMICS_MODEL` (default `gpt-6.1-sol`, medium effort), `DYNAMICS_PROMPT`,
`RUN_ID`, `JUDGES="<model> ..."`, `SKIP_SEQUENCES=1`, `PREDICT_PARALLEL`, `SEQ_PARALLEL`,
`JUDGE_PARALLEL`. The default judges are Claude Fable 5.2, Gemini 4 Carbon
and Kimi K3.1 Pro (no OpenAI judge, so none shares a family with the dynamics model).

Outputs go to `traces/career_planning_calibration/` (not committed):

```
rollouts/<dynamics model>__<prompt name>/<planner>/<objective>__init<i>__s<seed>.json
runs/<split>_core__<dynamics model>-<effort>__<prompt name>/{predictions.json, sequences/, labels/, report.md, results.json}
```

An interrupted run resumes under the same run id. After editing the prompt, the environment or
the engine, pass a new `RUN_ID` so new predictions are not mixed with cached ones.

## Judging

- Single step (`judge_prompts/judge_step.md`): the 12 largest factor changes, excluding outcome
  factors, each rated for direction (correct / wrong / neutral) and magnitude (too big / about
  right / too small) against the quarter scale in the prompt.
- Trajectory (`judge_prompts/judge_trajectory.md`): coherent yes/no, plus frozen / unresponsive
  / implausible flags. Checkpoints are the start, after Fall Y2, after Summer Y2, after Winter
  Y3, and graduation. Only coherence enters the report.
- Step judges see the results of the quarter's outside decisions (admitted or rejected, result
  tier, unsolicited offers, a backed-out placement) and a factor-ownership list generated from
  `state.yaml`, not the dynamics model's reasoning. Judges never see a case's purpose or
  expected result. Temperature 0.2.
- Model-specific ratings use the `model_transition` saved from the LLM phase trace, so later
  engine changes are excluded; each judged run writes `step_attribution.json`.
- Each run copies the judge templates into `runs/<id>/judge_prompts/`; to change the rubric
  without losing earlier labels, start a new run id.

`report.py` also checks every case whose `review_expectations.application_decision` is `reject`
or `admit_or_offer_at_exact_tier` against the dynamics model's selection events, with no judge
involved, and tabulates how often the model selects at each stated `acceptance_probability`.
Missing observations are reported as missing, never as passing.
