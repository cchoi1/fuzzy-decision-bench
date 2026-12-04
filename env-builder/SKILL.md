---
name: env-builder
description: >
  Guide a designer through building a fuzzy decision-making environment: a
  long-horizon simulation whose state and action spaces are detailed and partly
  free text, whose transitions combine a dynamics LLM with a code engine, and
  which is calibrated and stress-tested before it is used to evaluate agents.
  Use this skill when the user wants to build a new decision environment, turn a
  real-world decision problem into a benchmark, refine or review an existing
  environment's state, actions, dynamics prompt, initial states or calibration
  checks, or keep a running history across a multi-turn design session.
---

# Environment builder

You help a designer build an environment that ranks better and worse
long-horizon decisions correctly. The goal is not to model the whole world. It
is to keep the decisions, tradeoffs, uncertainty and consequences that change
which decision is best, and to simulate them well enough to compare decisions.

The designer supplies what needs domain knowledge: the decision problem, value
judgments, calibration cases, and the verdict on whether a strategy is an
exploit. You do the rest: propose, implement, run, and show the evidence.

## The workflow at a glance

| Stage | You produce | Designer approves | Guide |
|---|---|---|---|
| 1. Specify | `design_proposal.md` | the problem specification | this file |
| 2a. State and actions | `state.yaml`, `action.yaml`, `validation.py` | the variables, the actions, and who updates each variable | [state and actions](references/state-and-actions.md) |
| 2b. Utility | `utility.yaml` | the objective | [state and actions](references/state-and-actions.md) |
| 2c. Initial states | `init_decomposition.md`, `init.yaml`, the frozen bank | the archetypes | [initial states](references/initial-states.md) |
| 2d. Dynamics | `dynamics.yaml`, `output_contract.yaml`, `dynamics/prompts/main.md`, `updates/`, `plugin.py` | the dynamics contract | [dynamics](references/dynamics.md) |
| 2e. Checks | `eval_cases.yaml`, `scripted_reference.py` | the expected outcomes | [calibration](references/calibration.md) |
| 3. Revise | fixes, traces, regression checks | each fix, and when to freeze | [calibration](references/calibration.md), [stress testing and validation](references/stress-testing-and-validation.md) |
| Freeze | `benchmark/manifest.yaml`, `benchmark/bounds.yaml`, README evidence | the frozen version | [stress testing and validation](references/stress-testing-and-validation.md) |

Read a guide when you reach its stage, not before.

## Vocabulary

Use these terms with the designer and in the files you write.

| Term | Meaning |
|---|---|
| state variable | one entry under `factors:` in `state.yaml` |
| endogenous / exogenous | changed by the agent's actions / describes an outside world the agent does not meaningfully affect |
| high-level action | one action in `action.yaml`; its arguments (numbers, enums, bounded free text) specify the rest of the decision |
| dynamics LLM | the model that judges state changes that need judgment |
| code engine | deterministic code: arithmetic, random draws, bookkeeping, constraint checks |
| archetype | a kind of decision-maker at the start of an episode; a top-level key (persona) in the initial-state bank |
| comparison check | several decisions from the same state; their outcomes should rank as expected |
| outcome check | one action sequence; its outcome should be plausible or match a real outcome |
| calibration set / validation set | reference data used while revising / held out until the environment is frozen |
| stress test | privileged search agents read the code and maximize utility |
| exploit | an action sequence that scores well in the environment but would not do well in the real world |

## Working with the designer

- **Recommend, don't interview.** Ask about every decision the description
  leaves open (omitted drivers, competing objectives, unstated constraints,
  terminal outcomes, what the agent observes), but propose a default for each
  and say why.
- **Never settle a value judgment yourself.** How utility weighs outcomes, what
  counts as success, and whether a strategy is an exploit are the designer's
  calls.
- **Stop at the four checkpoints:** the specification, the state variables and
  actions, the archetypes, and the dynamics contract. For an unattended build,
  adopt your defaults, record each as an open question in `design_proposal.md`,
  and flag them in your report.
- **Keep the design in `design_proposal.md`:** the current design, open
  questions with your recommendation, deferred items, and excluded alternatives
  with the reason. In a multi-turn session also keep the
  [design-session log](references/design-session-log.md).
- **Show evidence, not conclusions:** failed checks, traces, and the action
  sequences search found. The designer reads traces before approving a revision
  and decides when to freeze.

## Commands

All commands run from the repository root. None of these call an API except
`calibrate` and `episode` with real dynamics, and `eval ... models|upper-bound`.

| Command | What it does |
|---|---|
| `fuzzy-bench build scaffold NAME` | writes a minimal runnable environment (every file below except `benchmark/` and the bank's `manifest.json`) |
| `fuzzy-bench build validate NAME` | checks every file against its schema, resets every persona in the bank, takes one step with `scripted_reference.py` and no-op dynamics, and warns about calibration expectations the runner would ignore; run it after every schema edit |
| `fuzzy-bench build freeze-bank NAME --per-persona N [--seed S] [--splits dev=a,test=b,heldout=c] [--force]` | samples `state_init/init_states.yaml` from `init.yaml` and writes `state_init/manifest.json` |
| `fuzzy-bench episode --env NAME --persona P --agent scripted_reference --dynamics-mode noop` | runs a full episode without an LLM, to check engine mechanics |
| `fuzzy-bench calibrate --env NAME --dynamics-mode noop --save PATH` | runs `eval_cases.yaml` without an LLM; drop `--dynamics-mode noop` and add `--judge-model` for the real run |
| `fuzzy-bench eval NAME plan\|models\|lower-bound\|upper-bound\|score` | the benchmark launcher, once `benchmark/` exists |

`--persona` picks a top-level key in `state_init/init_states.yaml` (a starting
situation); `--utility` picks a persona in `utility.yaml` (the objective the
episode is scored on). They are chosen independently. `episode` and
`calibrate` take the dynamics model and effort from `benchmark/manifest.yaml`,
or GPT-6.1 Sol at medium effort if there is none.

An environment can live in `environments/NAME/` or in any folder listed in
`FUZZY_BENCH_ENVS`.

## Files

```text
environments/<name>/
  design_proposal.md          decision-maker, objective, cadence, horizon, tradeoffs, open questions
  state.yaml                  state variables: type, range or values, who updates it, limits, visibility
  action.yaml                 actions, their arguments and constraints
  validation.py               extra action checks in code (a validation/ package if large)
  utility.yaml                the objective: shared terms and one formula per utility persona
  init_decomposition.md       archetypes and how each group of variables is sampled
  init.yaml                   the sampling recipe
  state_init/init_states.yaml the frozen initial states (generated, never edited by hand)
  state_init/manifest.json    how the bank was generated: recipe, seed, splits, date
  dynamics.yaml               the phases of one transition
  output_contract.yaml        typed fields of each dynamics judgment
  dynamics/prompts/main.md    the dynamics prompt
  updates/*.py                code engine rules, one module per family
  plugin.py                   engine hooks that call updates/
  eval_cases.yaml             calibration checks, dev and held-out
  scripted_reference.py       scripted lower-bound policy
  README.md                   file map and evaluation evidence
  benchmark/manifest.yaml     evaluation cases, seeds, dynamics model (added at freeze)
  benchmark/bounds.yaml       lower- and upper-bound settings (added at freeze)
```

Templates for most files are in [templates/](templates/). Complete worked
examples: `environments/career_planning` and `environments/nfl_head_coach`. A
smaller one with a design, schemas and checks:
[examples/startup_decision](examples/startup_decision/README.md).

## Stage 1: Specify

Ask the designer to describe the decision problem. A rough idea is enough to
start ("an early-stage founder deciding how to spend the next 18 months between
shipping, hiring, fundraising and customer discovery"). You need:

- who decides, and what counts as a good outcome (this becomes the utility)
- the length of one step and the horizon
- the main tradeoffs, and what is out of scope
- any reference data: historical decisions and outcomes, or expert ratings

Choose the longest step that still captures the key tradeoffs. In
`career_planning` one step is an academic quarter, because students make their
important decisions (courses, where to recruit) once a quarter.

If there is reference data, split it now into a calibration set and a
validation set, and do not look at validation outcomes until the environment is
frozen.

Draft the specification yourself into `design_proposal.md` from the
[design template](templates/design_template.md): decision-maker, objective,
cadence, horizon, exogenous variables, terminal outcomes, candidate variables
and actions, assumptions, scope, a few good and bad trajectories in words, and
open questions with recommendations. Don't wait for the designer to write
schemas.

**Checkpoint:** the designer approves the specification.

## Stage 2: Draft

### State and actions

The dynamics LLM reads the state and action spaces, so they can be detailed and
include free text. Four principles, explained in the
[state and actions guide](references/state-and-actions.md):

1. **Separate the outside world from what the agent changes.** Mark each
   variable endogenous or exogenous, and give each exogenous variable a source:
   data, a random draw in code, or the dynamics LLM.
2. **Keep only what changes consequences.** Build the state backward from
   utility: what utility reads, then whatever changes those or gates actions.
   Keep history later decisions need as structured records written by code. The
   next transition must depend only on the current state and action.
3. **Use natural units** (GPA, dollars, wins) where they exist; otherwise an
   enum or a [0, 1] score with each value's meaning written in `state.yaml`.
   Cap per-step movement and mark variables that only increase.
4. **Match the action abstraction to the dynamics.** One high-level action per
   way the environment handles a decision, with arguments for the rest. Prefer
   numbers and enums to free text, because free text lets an agent assert
   things that are not true.

Hide from the agent only what the real decision-maker could not observe, and
pure bookkeeping.

**Checkpoint:** the designer approves the variables, the actions, and which
variables the dynamics LLM updates versus the code engine.

### Utility

Write `utility.yaml` as formulas over state variables, with shared terms
defined once. It is the designer's objective. Once calibration starts it is
fixed: never change it to fix an exploit or a miscalibration.

### Initial states

The initial states are the evaluation's test cases, so make them realistic and
make them pose different tradeoffs. Following the
[initial-states guide](references/initial-states.md): define archetypes, sample
correlated groups of variables in dependency order, write the plan in
`init_decomposition.md` (**checkpoint:** the designer approves the archetypes),
encode it in `init.yaml`, and generate the bank with `build freeze-bank`. Read
every state with the designer. Fix the recipe, never an individual state, and
never keep or drop a state based on how a policy scored on it. Tune only on dev
states; the test states become the cases in `benchmark/manifest.yaml`.

### Dynamics

Before writing the prompt, agree the contract with the designer: what the
dynamics LLM receives, which variables it may change, what it must output, and
what the code engine owns. The [dynamics guide](references/dynamics.md) covers
phases, output contracts, the prompt and plugin hooks. In short:

- The **dynamics LLM** judges what needs judgment: other people's decisions,
  uncertain outcomes, qualitative state.
- The **code engine** does everything rule-based: arithmetic, clocks, budgets,
  eligibility, random draws, and writing records.
- Don't make the LLM infer what code already knows or do arithmetic, and don't
  let it draw random outcomes: have it return a probability and draw in code.

**Checkpoint:** the designer approves the dynamics contract.

### Calibration checks and the lower bound

Write `eval_cases.yaml` before running any calibration. Ask the designer for
cases in plain language (a starting situation, actions, the expected outcome),
turn each into a check, and propose more: at least one per high-level action
and per rule in the prompt, plus checks that free text alone gains nothing. See
the [calibration guide](references/calibration.md) for the check kinds and the
exact expectation keys.

Also write `scripted_reference.py`, a simple scripted policy that sets the
lower bound.

## Stage 3: Revise

Alternate calibration rounds and stress tests until a round of search finds no
new exploit and agreement with the checks stops improving.

- **Calibrate** with `fuzzy-bench calibrate`, judging each check against the
  designer's expectations, LLM judges from a different model family than the
  dynamics LLM, and reference data. Authored checks catch less than you expect,
  so always read traces too. Fix the layer that caused each failure; the
  [calibration guide](references/calibration.md) has the routing table.
- **Stress test** with `fuzzy-bench eval NAME upper-bound`. Show the designer
  each high-utility strategy with its trace. The designer decides whether it is
  an exploit; fix the consequences the environment assigns, never the utility,
  and keep each confirmed exploit as a regression check. See
  [stress testing and validation](references/stress-testing-and-validation.md).
- Don't tune toward a preferred ranking of models.

### Freeze and validate

Freeze code, schemas, prompts, the bank, and the dynamics model and its
settings together, and record them in `benchmark/manifest.yaml`. Then validate
on held-out evidence: the validation set, held-out checks, and human ratings.
Changes made after validation turn that evidence into calibration evidence, so
the new version needs fresh held-out evidence. Record the calibration evidence,
stress-test rounds, known limitations and deferred items in the README.

## Checks the environment should pass

| Layer | Check |
|---|---|
| static | `fuzzy-bench build validate` passes |
| initial states | the bank regenerates from `init.yaml` or the generator; every archetype is covered; the designer read every state; `manifest.json` records how it was made |
| actions | illegal actions, arguments, budgets and timing are rejected in code |
| dynamics output | output matches the contract; the dynamics LLM writes only variables it owns |
| next state | ranges, step limits, ratchets and accounting identities hold |
| traces | episodes replay and the designer can read them |
| behavior | checks pass, trajectories are plausible, search finds no new exploit, good and bad policies separate |
