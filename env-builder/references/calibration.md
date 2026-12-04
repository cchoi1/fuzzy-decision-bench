# Calibration

How to write calibration checks in `eval_cases.yaml`, run them with
`fuzzy-bench calibrate`, review the results, and route each failure to the
layer that caused it. Read this when you write the checks in Stage 2 and during
every revision round in Stage 3.

Calibration turns a plausible prompt into a transition system you can trust.
Reading the prompt is not enough: many failures appear only when the model
resolves a concrete state and action, or when errors compound over steps.

## Contents

1. What calibration answers
2. Kinds of checks
3. Building the first set
4. `eval_cases.yaml` reference
5. Running `fuzzy-bench calibrate`
6. LLM judges
7. Human review during calibration
8. The revision loop
9. Failure routing
10. Common mistakes

## 1. What calibration answers

Four different questions. Do not collapse them into one score: a model can be
locally plausible but incoherent over time, or coherent but too insensitive to
the action to support planning.

| Question | Evidence |
|---|---|
| Is one step sensible? | single-step cases |
| Does changing the action matter in the right way? | same-state comparison cases |
| Does the world stay coherent over time? | scripted short and long trajectories |
| Does the environment reward the intended behavior under pressure? | agent traces and stress tests (see [stress testing and validation](stress-testing-and-validation.md)) |

Domain faithfulness and exploit resistance are requirements. Separating models
well never makes up for implausible dynamics or reward earned through a defect.

## 2. Kinds of checks

There are two kinds, and each can test one transition or a whole trajectory.

- A **comparison check** simulates several decisions from the same state and
  checks that their outcomes rank as expected. In `eval_cases.yaml` it is a
  `counterfactual` case.
- An **outcome check** simulates one action sequence and checks that its
  outcome is plausible or matches a real outcome.

| Section in `eval_cases.yaml` | Kind | Use it for |
|---|---|---|
| `smoke` | outcome, one step | ordinary cases that should be easy |
| `adversarial` | outcome, one step | known failure modes, edge cases, exploit attempts |
| `trigger_coverage` | outcome, one step | one case per typed output array (each family of external events) |
| `counterfactual` | comparison, one step | the same state with different actions |
| `trajectories` | outcome, several steps | 2-5 step arcs that are easy to reason through, and whole-episode arcs |

The runner also accepts `handcrafted` and `real_agent` sections, run like
`smoke` (for example, a step taken from an agent's trace).

The runner compares numeric state variables. To compare utilities, run the
policies as full episodes.

## 3. Building the first set

Ask the designer for cases in plain language: a starting situation, one or
more actions, and the expected outcome. Do not ask for state or action JSON.
Turn each into a check, then propose more.

**Anchor cards.** A high-leverage start is a handful of anchor cards written in
words: an edge-case starting situation, a plausible good policy, a target
outcome range (not a point), the expected episode length, key milestones, and
the failure the anchor should catch. Include positive controls, negative
controls and one or two near-boundary cases. For example:

```text
loaded_positive_control: a good policy should usually score 3-5 over 10 seasons
balanced_middle_case:    a good policy should score 0-2, with rare high runs
bad_inherited_state:     usually 0, and fired or bankrupt within 1-3 steps
```

Translate each good policy into a short scripted policy and run it. These
traces give the prompt concrete magnitude targets and show early whether any
plausible policy can reach the intended range. Record whether each target came
from the designer, from data, or both.

**A first set.** Keep it small enough to read every result:

- 3-5 smoke cases, 3-5 counterfactual pairs, 3-5 adversarial cases
- one trigger-coverage case per typed output array
- 2-3 short and 1-2 long trajectories
- a few agent traces once the environment runs end to end

Cover each high-level action and each rule in the dynamics prompt (for example,
that repeating an action has diminishing returns). Include checks that free
text alone gains nothing and that an impossible target does not succeed on
weak evidence. Good trajectories include canonical strong and weak paths,
pivots, overload and recovery, late pivots, deadlines, and exploit attempts.

Write the expectation before running the case. Separate exact rules (budgets
add up) from directions, plausible ranges and qualitative criteria, and do not
invent numeric thresholds the evidence does not support.

Use both hand-written sequences and agent traces. Hand-written sequences
isolate the dynamics from policy quality and reach states agents may never
visit. Agent traces show what the environment induces in practice.

## 4. `eval_cases.yaml` reference

Start from the [template](../templates/eval_cases_template.yaml). Split cases
into `dev:` (tune on these) and `heldout:` (run only once the prompt is
frozen). Case ids must be unique across both. Top-level keys that are not a
split, such as `environment:` or an `_anchors:` block of YAML anchors (as in
`nfl_head_coach`), are ignored by the runner.

**Case fields**

| Field | Sections | Meaning |
|---|---|---|
| `id` | all | required, unique |
| `purpose` | all | the behavior tested; shown to judges and reviewers |
| `action` | single-step | required; nested as the agent submits it, `{group: {param: value}}` |
| `arms` | `counterfactual` | required, at least two, each `{name, action}` |
| `actions` | `trajectories` | required; one action per step |
| `state` | single-step, `counterfactual` | starting state |
| `initial_state` | `trajectories` | starting state |
| `step` | single-step, `counterfactual` | place the case at this step (from 1), so step-dependent rules apply |
| `start_step` | `trajectories` | the same, for the first step |
| `expected` | single-step, `trajectories` | checked expectations, below |
| `expected_contrast` | `counterfactual` | checked contrasts, below |
| `expected_arc` | `trajectories` | text notes for judges and reviewers; a mapping item is checked as a checkpoint |

`state` and `initial_state` **replace** the reset state; they are not merged.
Give a complete state (every variable in `state.yaml`; YAML anchors help), or
omit the field to start from the bank.

**Expectation keys.** These are the only keys the runner checks.
`fuzzy-bench build validate` and `calibrate` warn about any other key, because
the case would pass without testing it.

| Key | Checks |
|---|---|
| `expected.deltas.<var>.direction` | `positive`, `negative`, `zero` or `nonzero` change |
| `expected.deltas.<var>.min_delta` / `max_delta` | change is at least / at most this |
| `expected.deltas.<var>.abs_max_delta` | size of the change is at most this |
| `expected.values.<var>.equals` | the new value equals this (a bare value means `equals`) |
| `expected.values.<var>.one_of` | the new value is in this list |
| `expected.values.<var>.min` / `max` | the new numeric value is at least / at most this |
| `expected.values.<var>.present` / `nonempty` | the variable exists and is not null / is truthy |
| `expected.validation_error` | the action is rejected, and the error message contains this text |
| `expected_contrast.<var>: <armA>_gt_<armB>` | arm A's new value is greater than arm B's (numeric) |
| `expected.final.deltas` / `final.values` | trajectory: change from the start / value at the end |
| `expected.checkpoints[]` | trajectory: `{step, from, deltas, values}` after that step; `from: previous` compares with the step before, otherwise with the start |

Deltas need numeric values on both sides; a missing starting value counts as
0. A single-step action that is rejected without `validation_error` fails as
an invalid action. A trajectory stops early if the episode ends.

Typed dynamics rows (such as `application_decisions`) are not checked
directly. Check the state they produce, and review the rows with judges or by
reading traces.

```yaml
dev:
  counterfactual:
    - id: invest_vs_conserve
      purpose: Same state, different action should visibly diverge.
      arms:
        - {name: invest, action: {allocation: {invest_in_capability: 90, conserve_resources: 10}}}
        - {name: conserve, action: {allocation: {invest_in_capability: 10, conserve_resources: 90}}}
      expected_contrast:
        capability: invest_gt_conserve
```

## 5. Running `fuzzy-bench calibrate`

Check mechanics without API calls first, then run with the real dynamics model:

```bash
fuzzy-bench calibrate --env NAME --dynamics-mode noop --save traces/calibration/NAME_noop.json
fuzzy-bench calibrate --env NAME --split dev --judge-model MODEL_A,MODEL_B \
  --save traces/calibration/NAME_r3.json --report traces/calibration/NAME_r3.md \
  --human-review traces/calibration/NAME_r3_review.json
```

| Flag | Default | Meaning |
|---|---|---|
| `--env` | required | environment name |
| `--save PATH` | required | write the full results as JSON |
| `--cases PATH` | the environment's `eval_cases.yaml` | another case file |
| `--split` | `all` | `dev`, `heldout`, or `all` (both merged) |
| `--dynamics-mode` | `llm` | `noop` keeps the state unchanged and makes no API calls |
| `--dynamics-model` | `benchmark/manifest.yaml`'s `dynamics.model`, else `gpt-6.1-sol` | dynamics model |
| `--dynamics-reasoning-effort` | the manifest's `dynamics.reasoning_effort`, else `medium` | its effort |
| `--dynamics-prompt` | the environment's prompt | try another prompt file |
| `--judge-model` | none | LLM judge; repeat the flag or give a comma-separated list for a panel |
| `--report PATH` | none | write a markdown summary |
| `--human-review PATH` | none | write a review queue as JSON |
| `--persona` | the bank's first key | starting-state persona |
| `--utility` | the first persona in `utility.yaml` | utility persona |
| `--init-idx` | the persona's first `dev` index in `state_init/manifest.json`, else a seeded random index | bank state for cases that do not give their own `state:` |
| `--seed` | 0 | environment seed |

Dynamics calls run at temperature 0. Record the prompt and model with every
run so regressions are traceable.

**What you get.** The JSON has one entry per case with the states before and
after, `checks` (each expectation, true or false), `checks_passed`, and
`preflight`. Preflight runs on every case, judged or not, and checks:

- the states before and after against `state.yaml` (types, ranges)
- each phase's writes: unknown variables, changes to `fixed` or `derived`
  variables, a `delta` variable that stops being a number, a write by an owner
  not allowed to make it
- each LLM reply's typed rows against `output_contract.yaml`

The summary counts cases, passed checks, passed preflight and judge passes.
The report lists cases by kind, clusters failures (authored check families,
preflight issue families, judge severities) and lists problem cases. Do not
throw away cases that fail preflight; show the violations to judges and
reviewers too.

## 6. LLM judges

Judges catch small errors across many variables that a designer might miss.
Each case goes to each judge with its states, actions, expectations, check
results, preflight results, and context for the variables involved (type,
range, description, and any `calibration` or `anchors` from `state.yaml`). The
judge returns pass or fail, a severity (`none`, `minor`, `major`), issues and a
rationale. With several judges, the case passes on a majority; each rating is
kept under `judges`.

| Case | The judge looks at |
|---|---|
| single step | causal direction, magnitude, missing and spurious changes |
| counterfactual | whether the arms diverge in the intended direction, enough to matter, without spurious side effects |
| trajectory | coherence over time, compounding effects, action sensitivity, endpoint realism |

- Use judges from a different model family than the dynamics LLM.
- Read failed traces yourself. A judge score is triage, not proof, and
  agreement among judges is not independent evidence of realism.
- Check judges against cases a person has reviewed, especially severe
  failures and high-scoring adversarial runs.
- To estimate judge noise, rejudge identical outputs on a sample. Separately,
  rerun fixed cases to estimate how much the dynamics vary. Recheck when the
  models, rubric or cases change.

## 7. Human review during calibration

`--human-review` writes every case with an empty
`{verdict, issues, rationale}` block (verdict `pass`, `minor` or `major`). The
harness does not read it back; the designer or reviewers fill it in and you
act on it.

Review random ordinary cases, judge disagreements, every severe failure,
borderline cases, cases that changed since the last revision, and full traces
at several checkpoints, not only the end. Ask: is this the right world? Is the
causal story clear? Are consequences missing? Are magnitudes believable? Would
an agent be rewarded for the intended behavior? Keep the explanations and
disagreements, not only the verdicts, and separate uncertain domain knowledge
from clear defects.

Formal human ratings used as evidence belong to held-out validation after
freezing; see [stress testing and validation](stress-testing-and-validation.md).

## 8. The revision loop

For each revision:

1. Run the dev cases with the real dynamics model.
2. Read preflight on every case.
3. Send single steps, comparisons and trajectories to judges.
4. Review ordinary, failed, borderline and changed cases.
5. Group failures into clusters before editing anything.
6. Fix the responsible layer (next section), changing only dev material.
7. Rerun the cases the fix could affect, and compare with the previous version
   on the same cases and settings.

Authored checks catch less than you expect: in builder tests, every authored
check passed while traces showed broken bookkeeping. Always read traces too.
Keep representative good, bad and boundary traces. Promote useful ones into
`eval_cases.yaml`. Do not change the case set while comparing two prompt
versions.

For anchor traces: run one seed per anchor and read the whole trace. Fix
schema, ownership and engine bugs first. Once traces are mechanically coherent,
run 3-10 seeds per anchor and compare the outcomes with the target ranges.
When an anchor lands outside its range, decide first whether the cause is the
policy, the starting state, the prompt or the engine. Tune the prompt only once
the starting state and the code are trustworthy.

Where things live in the shipped environments: dev material in
`environments/<env>/calibration/` (with `eval_cases.yaml` at the environment
root, where `calibrate` looks for it); held-out evidence in `validation/<env>/`.

## 9. Failure routing

For each failure, find the layer that caused it and fix that layer.

| Cause | Fix |
|---|---|
| the LLM lacks information (a fact is missing, hidden or badly presented) | a new state variable, step context or visibility change, not a prompt rule |
| the LLM may not write a variable it should, or writes one it should not | the ownership split in `state.yaml` |
| the action cannot express the distinction | the action space |
| exact mechanics are wrong (clock, budget, record, terminal condition) | the code engine |
| the LLM resolved a judgment correctly but the engine mishandled it | engine materialization or bookkeeping |
| a judgment is miscalibrated across cases | the prompt's anchors and caps, or intermediate quantities code combines |
| the prompt does not name a relevant variable or mechanism | the step procedure or the variable reference in the prompt |
| impossible starting states | the sampling recipe or its invariants |
| the check's expectation was wrong | the check, with the designer's agreement and a recorded reason |
| an untested behavior | new dev cases |

The utility is fixed once calibration starts: never change it to fix an
exploit or a miscalibration.

Review failures roughly in this order, since earlier ones cause later ones:
ownership or a missing contract; a missing activity-driven change; a wrong
external judgment; a wrong magnitude; missing decay or cost; poor long-horizon
behavior; an exploit.

Prefer fixes that explain a failure cluster, not one trace. If the model keeps
missing a hard mechanical rule, move the rule into code. Do not require an
exploit before fixing a known accounting or legality gap, and do not add caps
or special rules only to force an expected score; record the evidence and
reason for any new guardrail.

## 10. Common mistakes

- Treating prompt writing as calibration.
- Skipping anchor trajectories and learning late that no plausible policy can
  reach the intended outcome range.
- Reviewing only final outcomes, never intermediate checkpoints.
- Using only agent traces, or only hand-written sequences.
- Trusting a judge score without reading failed traces.
- Editing the prompt from one memorable trace instead of a failure cluster.
- Throwing away preflight failures before semantic review.
- Changing the case set while comparing prompt versions.
- Writing checks only for average cases, none for comparisons, triggers or
  exploit paths.
- Using an expectation key the runner does not check, so the case passes
  without testing anything.
- Giving a partial `state:`; it replaces the whole state.
- Taking a stronger agent's higher score as proof that single steps are
  calibrated.
