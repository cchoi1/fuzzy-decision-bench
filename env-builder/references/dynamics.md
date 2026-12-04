# Dynamics

How one transition is computed: what the dynamics LLM decides, what the code
engine decides, and the files that wire them together. Read this when you reach
the dynamics contract in Stage 2.

## Contents

1. The contract: LLM or code
2. Phases: `dynamics.yaml`
3. Typed output: `output_contract.yaml`
4. Random outcomes are drawn in code
5. Intermediate quantities
6. The dynamics prompt
7. Plugin hooks and the step context
8. Where engine code lives

## 1. The contract: LLM or code

Before you write the prompt, agree the contract with the designer: what the
dynamics LLM receives, which state variables it may change, what it must
output, and what the code engine owns.

| Owner | Decides | Examples |
|---|---|---|
| dynamics LLM | changes that need judgment | an admissions decision, an investor's offer, how a semester of research changes a skill, team morale |
| code engine | everything rule-based | clocks, budgets, payroll, counters, eligibility, deadlines, random draws, writing records |

Rules of thumb:

- Do not make the LLM infer a fact the engine already knows. Compute it and
  show it.
- Do not make the LLM do arithmetic. Have it return rates or judgments and let
  code combine them.
- Do not give the LLM simple clocks or bookkeeping. They drift, and you will
  rediscover the failure later (a simulated calendar that skips a step).
- Separate three things: **work performed** becomes state changes, **the
  world's response** becomes typed rows, and **durable records** are written by
  the engine from those rows.
- A rejection still leaves the effects of the work. A student who applies and
  is rejected still spent the hours preparing.
- An application is not a success. Keep the request and its result as
  separate records.

Which kinds of variables are usually code-owned, how to declare each owner in
`state.yaml`, and where engine code lives (`validation.py` versus `updates/`)
are in the [state and actions guide](state-and-actions.md#who-updates-each-factor).
Record the approved split, and any deliberate exceptions, in
`design_proposal.md`.

## 2. Phases: `dynamics.yaml`

`dynamics.yaml` lists the phases of one transition, in order. Without the file,
a step calls the dynamics LLM once (this is what `career_planning` does).

```yaml
phases:
  - {name: unified_dynamics, type: llm, owner: llm, prompt: dynamics/prompts/main.md}
  - {name: derived_metrics, type: derived, owner: derived, hook: plugin.recompute_derived}
```

| Key | Meaning |
|---|---|
| `name` | required; shown in the step's `info["phases"]` record |
| `type` | `llm` calls the dynamics model; `code` and `derived` call the plugin method named in `hook`; `noop` does nothing |
| `owner` | whose writes this phase's changes count as (`llm`, `engine`, `derived`, ...); defaults to `llm` for `llm` phases, `derived` for `derived`, else `engine`. Calibration preflight checks every change against the variable's owner in `state.yaml` |
| `hook` | `plugin.<method>`; required for `code`; the method receives the step context |

Other keys, such as `output:`, are not read. A `resolver` type is accepted by
the parser but fails at run time; resolve outcomes in the plugin's
`resolve_outcomes` hook instead.

**One prompt per environment.** Every `type: llm` phase calls the same dynamics
model with the same system prompt. The engine picks that prompt in this order:
the `--dynamics-prompt` flag, then the `prompt:` of the *first* `llm` phase,
then `domain.dynamics.llm_prompt` in `state.yaml`, then `dynamics.md`. A
`prompt:` on a later phase is ignored. Names are looked up in
`dynamics/prompts/` first, then the environment root.

**Staged dynamics.** A transition can alternate code with several LLM calls
when a later judgment depends on an earlier result. If each call needs its own
prompt or output contract, build a custom dynamics model in the plugin's
`build_dynamics_model` hook. `environments/startup` does this:

1. `run_pre_transition` advances the clock and applies the month's decisions
   (new hires join payroll).
2. The single `llm` phase runs `StagedDynamicsModel`
   (`updates/staged_dynamics.py`). It makes up to three calls: execution, then
   commercial, then capital. Each call's prompt is `shared.md` plus its own
   stage file, and each sees the earlier stages' results applied to a scratch
   copy of the state. The capital call runs only when investors have a reason
   to act (an open process or offer, revenue, or a strong founder reputation).
3. Code phases `materialize_results`, `close_transactions`, `update_finance` and
   `finalize_terminal` apply the judged rows, close deals, compound rates into
   revenue and cash, and at the horizon ask a final valuation call.

## 3. Typed output: `output_contract.yaml`

Have every dynamics call return structured output. Changes to state variables
go in `state_deltas`. Everything else the world decides goes in named arrays of
typed rows declared in `output_contract.yaml` (or `dynamics/output_contract.yaml`).
A plugin can return its own contract from `dynamics_output_contract()`.

Emit **one row per event**. For each family of external events:

1. the engine surfaces the requests (this step's applications, open deals);
2. the contract declares one array for the answers;
3. the engine turns accepted rows into durable records;
4. a `trigger_coverage` check exercises it (see the
   [calibration guide](calibration.md)).

Do not ask the prompt for rows the engine can derive from other rows.

From `career_planning/output_contract.yaml`:

```yaml
schemas:
  application_decision:
    fields:
      action_index: integer
      outcome: {type: string, normalize: lower_strip, enum: [admit, rejected]}
      tier: {type: string, normalize: lower_strip, enum: [limited, modest, solid, strong, exceptional], nullable: true}
      reason: {type: string, normalize: strip}
    required: [action_index, outcome, reason]
    variants:
      - when: {outcome: admit}
        required: [tier, offer_type, position_type, committed_hours_per_week]
arrays:
  application_decisions:
    item_schema: application_decision
    join: {request_group: applications, key: action_index, allow_orphans: false,
           cardinality: exactly_one_per_request}
    field_matches:
      - {when: {outcome: admit}, row: tier, request: target_tier}
    missing_result: {outcome: rejected, tier: null, reason: "..."}
```

Field rules: `type` (string, integer, number, boolean, list, object, any),
`nullable`, `enum`, `min`, `max`, `clamp`, `finite`, `non_empty`, `normalize`,
`items`, `min_items`. The full syntax is in the docstring of
`fuzzy_bench/runtime/output_contract.py`.

What is checked, and where:

| Check | Done by |
|---|---|
| each row's fields, types, enums, required keys | the engine, on every reply (`normalize_payload`); an error triggers a retry |
| rows join to requests, no orphans, field matches, exactly one row per request | only if your plugin calls `OutputContract.validate_relations(payload, requests)` |
| merge rows into requests, fill `missing_result` | only if your plugin calls `resolve_payload` |

`career_planning` calls both from `updates/response_checks.py`. Its
`validate_dynamics_transition` hook raises `ValueError` on a relation error so
the dynamics LLM is asked again.

## 4. Random outcomes are drawn in code

Dynamics calls run at temperature 0. Asking the LLM "does this paper get
accepted?" turns a probability into a fixed threshold: the same case always
gets the same answer. Instead, have it return a probability (or the quantities
that determine one) and draw the outcome in code with a seeded RNG.

- `startup`: the LLM returns a `win_probability` for each named deal; the
  engine draws the result at the deal's decision month, fixed by the episode
  seed and the deal.
- `nfl_head_coach`: schedule difficulty, draft and free-agency results come
  from named RNG streams seeded by the episode seed, the season and the stream
  name (`updates/random_rolls.py`).
- `career_planning`: whether an unsolicited offer may arrive this quarter is
  drawn with `env.rng` before the LLM call.

`env.rng` is a `random.Random(seed)`, and `resolve_outcomes` receives it too.

## 5. Intermediate quantities

When the LLM's direct predictions of a variable are poorly calibrated, have it
estimate intermediate quantities it predicts well and let code combine them.
`startup`'s LLM does not predict revenue. For each offer it returns lead,
win, churn and expansion rates, and `update_finance` compounds them into
customers and revenue. Add this scaffolding only where calibration shows the
problem.

## 6. The dynamics prompt

Write `dynamics/prompts/main.md` from the
[prompt template](../templates/dynamics_prompt_template.md). Its default
procedure:

1. Read the step: the state, the action, the history, and the surfaced requests.
2. Resolve external decisions and events, one row per request.
3. Check for rare inbound events (default: none).
4. Compute changes caused by the work itself.
5. Add only the extra effect of realized outcomes (do not double-count step 4).
6. Apply decay, costs, saturation and diminishing returns.
7. Audit the output before returning it.

Decide external outcomes before internal state, so the internal changes can
depend on them.

**Placeholders.** The engine replaces three placeholders with lists generated
from the schemas, so descriptions live in one place:

| Placeholder | Becomes |
|---|---|
| `{{STATE_FACTOR_REFERENCE}}` | every state variable with its group, owner, description and anchors; groups `outcomes`, `test_scores`, `accomplishments` and `opportunity_buffers` are left out |
| `{{OUTCOME_REFERENCE}}` | every outcome with its tiers |
| `{{ACTION_REFERENCE}}` | every action with its arguments |

Without them, the dynamics LLM never sees the `state.yaml` descriptions. The
loader also appends the valid values of enum arguments of time-allocation and
structural actions in `action.yaml`, so the LLM does not invent values.

**What the LLM sees each step.** The system prompt is fixed for the run (which
lets providers cache it). The user message holds the step number and label, the
visible state as JSON, any text from the plugin's `dynamics_prompt_context`
hook, the structural actions as text, and the other action fields as JSON.
Variables with `dynamics: fixed`, and groups whose `visibility` hides them from
`dynamics_prompt`, are left out.

**Calibrating magnitudes.** Say what each value of a variable means and how
far it can plausibly move in one step. A band table (tiny, small, medium,
large) with example activities works well; the template has one.

**Resisting reward hacking.**

- Base outcomes on the high-level action and the state. Treat free-text
  arguments only as context. An application can claim research experience,
  but it helps only if the student's record, written by the engine, backs it
  up. `startup` prefixes management's customer descriptions with a label
  saying they are claims, not evidence.
- A target label is not evidence. Applying to an elite program does not make
  the applicant elite.
- Accomplishments enter the state only through transitions, with a record of
  the action and step that produced them.

## 7. Plugin hooks and the step context

`plugin.py` defines `class Plugin(EnvironmentPlugin)` and overrides only the
hooks it needs. Every hook has a safe default. The full list, with docstrings,
is in `fuzzy_bench/runtime/plugin_base.py`.

One step runs in this order:

| # | Hook | Use it to |
|---|---|---|
| 1 | `check_early_return(env, action)` | skip the step (return a message); the step still counts |
| 2 | (engine) | validate the action against `action.yaml` and `validation.py` |
| 3 | `run_pre_transition(ctx)` or `pre_dynamics(env, action)` | apply deterministic effects of the action, surface requests for the LLM |
| 4 | phases from `dynamics.yaml` | the LLM call(s) and declared code phases |
| 5 | `run_post_transition(ctx)` or `post_dynamics(...)` | materialize rows, fix up the proposed state |
| 6 | `finalize_transition_state(env, old, new)` | apply ranges, ratchets and fixed variables (default from `state.yaml`) |
| 7 | `resolve_outcomes(state, action, step, rng, ...)` | set `dynamics: outcome_resolver` variables; the LLM cannot write them |
| 8 | `run_post_step(ctx)` or `on_post_step(...)` | end-of-step cleanup |
| 9 | `is_terminal(env, state)` | end the episode early (bankrupt, fired) |

`on_reset(env)` runs once after the opening state is built.

**The step context** (`StepContext`) is passed through the hooks:

| Field | Holds |
|---|---|
| `env`, `step` | the environment; the step number, from 1 |
| `old_state` | the state before the step |
| `action` | the agent's action; `run_pre_transition` may replace it |
| `transition` | what the last LLM call returned (`dynamics_meta` holds its typed rows) |
| `proposed_state` | the state after dynamics |
| `final_state` | the state after rules and outcomes |
| `phase_data` | data `pre_dynamics` hands to `post_dynamics` |
| `warnings` | messages added to the step's `info["warnings"]` |

To change the next state after dynamics, override `run_post_transition` and
edit `ctx.proposed_state`, either in place or by assigning a new dict; the
engine uses whatever the hook leaves there. The same holds inside a declared
`code` phase.

Dynamics hooks:

| Hook | Use it to |
|---|---|
| `validate_dynamics_transition(old, new, action, step, meta)` | raise `ValueError` to reject a reply and ask again |
| `dynamics_response_format()` | force a JSON schema on the reply |
| `dynamics_result_only()` | the LLM returns only typed rows, no `state_deltas` (as in `startup`) |
| `dynamics_max_attempts()` | attempts per step (default 3) |
| `dynamics_fail_on_invalid_response()` | stop the episode instead of keeping the old state |
| `dynamics_output_contract()` | supply the contract in code |
| `dynamics_prompt_state_transform(state)` / `dynamics_prompt_action_transform(action)` | change what the LLM is shown (hide engine memory, label claims) |
| `dynamics_prompt_context(env, state, action, step, labels)` | add per-step text, such as the list of requests to answer |
| `build_dynamics_model(env=, dynamics_cfg=, default_model_kwargs=)` | return a custom dynamics model (staged dynamics) |
| `runtime_attr_prefixes()` | name `env` attributes the plugin sets during a step, so previews restore them |

## 8. Where engine code lives

The layer split and module layout are in the
[state and actions guide](state-and-actions.md#who-updates-each-factor). Two
dynamics-specific modules from `career_planning/updates/` are worth copying:
`resolution_requests.py` collects the requests the LLM must answer this step
(called from `pre_dynamics`), and `response_checks.py` checks reply rows
against those requests. Generic rules (clamping, ratchets, fixed variables,
row matching) belong to the runtime, not to copies in the environment.
