# Stress testing and validation

How to search for exploits, decide when to stop revising, freeze the
environment, and validate it on held-out evidence. Read this in Stage 3, once
the calibration checks mostly pass, and again at freeze.

## Contents

1. Exploit discovery with privileged search
2. When to stop
3. Freeze
4. Held-out validation
5. Cost tiers
6. Evidence separation and versioned scorecards

## 1. Exploit discovery with privileged search

Calibration checks test behavior you expect. Stress tests find behavior you
did not expect. A privileged search agent reads the environment code and
maximizes utility within a fixed budget, with forks and resets:

```bash
fuzzy-bench eval NAME upper-bound --dry-run     # settings and commands; no API calls
fuzzy-bench eval NAME upper-bound [--cases ID,ID] [--seeds 0] [--label L]
```

The searcher, its model and its budget are set under `upper_bound:` in
`benchmark/bounds.yaml`. Cases, seeds and the dynamics model come from
`benchmark/manifest.yaml`. Outputs go to `traces/<env>_bounds/<label>/upper_bound/`,
and `run.jsonl` there records each launch with its commit and settings.
Completed searches are skipped on rerun.

| Key | Meaning |
|---|---|
| `method` | `claude_code_search` (the `code-ub-searcher` Claude Code agent) or `codex_code_search` (a Codex agent); both play through `reference_search.py`. `released` means the bound is published only |
| `model`, `effort` | the searcher's model and effort |
| `budget` | successful step transitions per search, across all branches (`--budget` overrides) |
| `attempt_ceiling` | step attempts per search, including rejected actions (`--attempt-ceiling`) |
| `searches` | independent searches per case; the best complete one is kept (default 1) |
| `real_names` | ask for real organizations and people in free text (`--real-names`) |
| `max_parallel` | searches run at once |

For example, `career_planning` gives one Codex search 60 transitions (four
15-quarter episodes); `nfl_head_coach` runs three Claude searches of 40 season
transitions each and keeps the best. `--dynamics-model` swaps only the dynamics
model for a run.

The searcher is told to finish one whole trajectory first, then spend the rest
on materially different plans, and never to repeat an action to fish for a
lucky judgment or to touch the seed.

**The designer judges exploits.** Show the designer each high-utility action
sequence with its full trace. A surprising strategy that succeeds is not
necessarily an exploit: call it one only if it shows a reproducible defect or
contradicts the stated domain or objective. Use human review for consequential
or ambiguous findings; an LLM judge's plausibility rating alone is not enough.
Common families: unsupported claims in free text, resource accounting, action
ordering, terminal conditions, and gaps between the utility and the objective.

**Fix consequences, not utility.** For each confirmed exploit, propose a fix to
the consequences the environment assigns (an engine rule, the information the
LLM sees, a prompt rule backed by evidence), never to the utility. The designer
approves, edits or rejects each fix. Route the fix with the
[calibration guide](calibration.md)'s failure table.

**Regression checks.** Keep each confirmed exploit as a check in
`eval_cases.yaml`. Record its starting state, actions, the defect, the
responsible layer, the expected behavior after the fix, and a nearby legitimate
case the fix must preserve. Check the exploit's intended contrast; do not
require every adversarial policy to score below every ordinary one. After each
round, rerun earlier checks and search, since one fix can reintroduce another
failure.

**What search shows.** The result is the best validated episode found under a
stated budget, not a proven maximum, even though the tooling calls it the upper
bound. A search that finds nothing does not prove there are no exploits.
Record the families tested, the effort spent, confirmed failures and
unreviewed candidates separately.

## 2. When to stop

Repeat stress testing until a round of search finds no new exploit, and
calibration until agreement with the checks stops improving. Do not tune toward
a preferred ranking of models, and do not widen the spread between models by
making the dynamics less faithful. The designer decides when to freeze.

## 3. Freeze

Freeze these together, as one version:

- code: `plugin.py`, `updates/`, `validation.py`, `scripted_reference.py`
- schemas: `state.yaml`, `action.yaml`, `utility.yaml`, `output_contract.yaml`,
  `dynamics.yaml`
- prompts in `dynamics/prompts/`
- the initial-state bank and its `manifest.json`
- the dynamics model and its settings
- judge rubrics and the evaluation procedure

Record them in `benchmark/manifest.yaml`. In the shipped environments it
names the `initial_states` bank, the `dynamics:` block (`model`,
`reasoning_effort`, and the prompt or prompts), the episode length, and a
`run:` section with the evaluated `cases` (persona, utility, `init_idx`) and
`seeds`. `calibrate` and `episode` read their default dynamics settings from
the `dynamics:` block. Put lower- and upper-bound settings in
`benchmark/bounds.yaml`. Then record in the README the calibration evidence,
the stress-test rounds, known limitations and deferred items.

## 4. Held-out validation

After freezing, validate on evidence not used while revising. Choose human
evaluation, historical replay, or both, by what evidence exists; historical
data is not required. Add controlled contrasts and policy comparisons as fits.
Record each case's purpose, conditions, actions, source, expected behavior,
acceptance criterion and uncertainty.

The shipped environments keep this in `validation/<env>/`, run with
`bash validation/validate.sh <env>` (offline) or `--run` (paid, asks first):
`checks/` for held-out outcome, comparison and judge checks, `human/` for the
`career_planning` study, and `replay/` for `nfl_head_coach` and `startup`.

### Human evaluation

People play two roles. In **elicitation**, domain-informed reviewers define
anchor conditions, plausible policies, outcome ranges, causal contrasts and
failure modes. In **assessment**, they rate generated transitions and whole
trajectories against a fixed rubric. Assessment can be the main evidence of
faithfulness, not just a spot check on judges.

- Rate causal direction, magnitude, timing, missing consequences, action
  sensitivity, and what was known at decision time. Rate intermediate
  checkpoints, not only endpoints. Pairwise comparisons help where absolute
  ratings are hard.
- Include ordinary cases, boundary cases, failures and unusually successful
  trajectories, not only selected successes.
- Hide the environment version and agent identity, and randomize order, where
  you can. Use independent reviewers or fresh cases, and disclose overlap with
  the people or cases that set development targets.
- Record reviewer expertise, rubric version, assignment, individual ratings,
  explanations and how disagreements were handled. Disagreement may mean
  unclear instructions or several plausible outcomes; do not automatically
  repair toward the majority.
- Label human targets as elicited expectations, not observed frequencies.

### Historical replay

Map documented decisions into legal actions, and record the recoverable
starting conditions, milestones and outcomes. Document missing state,
ambiguous mappings, omitted external events, and selection bias in which
histories exist.

- Treat a history as one outcome under partly observed conditions, not a
  sequence to reproduce exactly. Assess direction, ordering and timing,
  magnitude, and the mechanism.
- Choose metrics by quantity: log or relative error suits positive scales;
  zeros, signs, categories and censored outcomes need other treatment.
- Full rollouts test accumulated error; checkpoints reset to observed states
  test single steps. Never feed observed future outcomes into the transition
  being tested.
- When records lack action details, have a model reconstruct the actions from
  public sources that leave out the outcomes, and mark documented versus
  inferred details. Compare only variables with real counterparts.
- Report error next to a simple forecast from the opening state alone, so the
  replay's added value is visible.
- Rank agreement across cases compares different starting points: it is
  evidence about outcomes, not about how decisions compare.
- Test whether errors depend on the decisions taken (for example, regress log
  error on decision features). An error shared across strategies leaves
  comparisons intact; one that tracks strategy does not.
- Guard against contamination: use steps after the dynamics model's knowledge
  cutoff, or test whether the model recognizes the case and report results on
  unrecognized ones.
- Split development and validation by entity (company, tenure, person), not by
  step. `nfl_head_coach` tuned on five real tenures in
  `environments/nfl_head_coach/calibration/real_world_replay/` and validates on
  others in `validation/nfl_head_coach/replay/`.

Agreement with history alone does not validate counterfactuals the history
never shows; use contrasts and human review for those.

### Controlled contrasts

Hold the state fixed and vary one action. Before running, write the expected
difference and its justification, citing evidence where possible. A contrast
can concern one outcome without claiming either action is better overall. It
tests agreement with stated expectations, not observed counterfactuals, so
when it disagrees, check both the environment and the justification.

### Policy comparisons

- **Expert comparisons.** After freezing only, experts compare blinded
  trajectories of two agents from the same start and objective, with scores
  and identities hidden. Compare environment-expert agreement with
  expert-expert agreement, and sample pairs with both large and small utility
  gaps. Never use these to inform calibration.
- **LLM-judge comparisons.** Use a judge from a different model family than
  the dynamics LLM, and only if it agrees with experts about as well as experts
  agree with each other.
- **Scripted-policy ordering.** Simple policies whose order is obvious, written
  down in advance (never raising money versus raising when runway is short).
  This tests large gaps only.

When comparing agents, use the same frozen bank, version and comparable
budgets, and never select openings by policy scores. Report separation relative
to scenario and run-to-run variation, intervals for paired differences
(resampling scenarios, keeping repeated runs within them), the gap to the best
policy search found, and the consequential differences in strategy (timing,
sequencing, resource use, adaptation), checked in traces. A few seeds support a
pilot, not a stable ranking.

## 5. Cost tiers

Spend in proportion to what a revision threatens.

| Tier | Checks | When |
|---|---|---|
| 0 | `build validate`, preflight, accounting, ownership, legal actions | every revision |
| 1 | targeted single steps and same-state contrasts | changes to local behavior |
| 2 | anchor trajectories reviewed by people, historical replays | batches of dynamics changes |
| 3 | exploit regressions and fresh search | incentive changes and major revisions |
| 4 | agent comparisons across starting states and repeated runs | candidate stable versions |

Stop expensive runs when cheap checks find blocking defects. Escalate what a
revision directly threatens: a reward change triggers exploit tests; an
observation change triggers information and policy checks. Cheap exploit
regressions can run with tiers 0-1. Start with pilots, measure variance and
cost, then spend more on what remains uncertain. Never substitute a cheaper
dynamics model while claiming to validate the target one. Reuse earlier
results only when nothing they depend on changed, and label them as reused.

## 6. Evidence separation and versioned scorecards

Use development evidence for tuning, validation evidence for milestone
decisions, and untouched reporting evidence only after freezing the
environment and the evaluation procedure. Group related histories and
near-duplicate scenarios when splitting, and fix split rules before seeing
policy scores.

Any case that informed a fix is development evidence from then on, whatever
its folder is called. If reporting results lead to a change, disclose the
reuse and get fresh reporting evidence before claiming an untouched result.
If none is available, report that limitation instead of relabeling. This holds
for human-reviewed cases and replays alike.

Keep one dated scorecard per candidate version, with:

- code, schema and prompt versions; dynamics, agent and judge settings; case
  set, rubric, bank and seed identifiers
- validation sources, coverage, split roles, uncertainty and reviewer procedure
- faithfulness, exploit resistance and usefulness for evaluation reported
  separately, with acceptance criteria and a comparison with the previous
  version
- failed cases, responsible layers, fixes, regressions and trace links
- judge and reviewer disagreements, statistical uncertainty, limitations
- search and run budgets, measured costs, and checks skipped, reused, failed
  or not applicable

Keep per-case evidence under the aggregates. Mark missing results as
unmeasured, not passing. Limit claims to the evidence, scenarios and search
effort actually evaluated.
