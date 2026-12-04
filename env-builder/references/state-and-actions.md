# State and Actions

How to choose state variables (factors) and actions, and how to write them down in
`state.yaml`, `action.yaml` and `utility.yaml`. Read sections 1 and 2 while designing;
use sections 3 to 5 as a field reference while writing the files.

## Contents

1. Principles
2. Design process
3. `state.yaml` reference
4. `action.yaml` reference
5. `utility.yaml` reference
6. Review checklist

## 1. Principles

### State

**Keep the smallest state that still predicts what matters.** If factor D is (nearly) a
function of A, B and C, and nothing else depends on A, B or C except through D, keep D
and drop the rest. If some action moves A but not B, keep them apart. Example: keep
`operating_margin` alone only if no action affects `revenue` and `costs` separately;
a marketing action that raises revenue means you need both. Test: draw the causal
graph; a bottleneck node can replace its parents.

**Disentangle coupled factors.** When A and B drive each other, look for shared
underlying causes and model those instead. `employee_satisfaction` and `productivity`
may both follow from `management_quality` and `workload`; two independent subsystems
are cheaper to model and easier to explain. Test: write each factor's transition; if
they share inputs, try to split the inputs into independent groups.

**Use concrete quantities.** Prefer natural units ("$50M cash", "18 months of runway")
over abstract [0, 1] scores, which need a rubric before anyone can read them. Keep a
[0, 1] score only for quantities that are truly subjective (culture fit), and define its
levels (section 2).

**States describe the world; actions describe choices.** A factor named like something
you allocate (`integration_load`) should be renamed to the condition it describes
(`integration_friction`). An action is a choice ("set integration type to acqui-hire"),
never a consequence ("morale improves").

**Respect the cadence.** Every factor must change meaningfully at the step length, and
every action must make sense at it. A quarterly model aggregates daily quantities
(quarterly average price) or leaves them out. Mixing cadences gives stale or noisy
factors.

**Prefer implicit capture.** Before adding a factor, check whether an existing one already
carries the information. A willingness-to-sell curve over price levels already reflects
competing bidders, board alignment and acquirer reputation. A factor earns its place only
if no other factor carries its information and some action or future state depends on it.

**Collapse redundancy, sometimes to zero.** If a list of product lines exists,
`platform_breadth` and `platform_extensibility` scores are lossy summaries of it; drop both.
Order of preference: structured values (lists, records, enums) > concrete derived
quantities > abstract scores.

**Name factors so their meaning is clear.** Say what entity it belongs to, what it
measures, and whether it is a rate, level, score or status: `arr_growth`, not `growth`;
`ma_status` (an enum that can say "evaluating" or "walked away"), not `ma_done`.

### Actions

Think of an action as `a_t = (tau_t, phi_t)`: a transition operator `tau_t` chosen from a
finite catalog, plus its typed or generated payload `phi_t`. Benchmark difficulty comes
from latent consequences, long horizons, partial observability and open-ended payloads,
not from many action species.

**Name a separate action only when its dynamics differ.** Give an action its own name
when it changes the factors it updates, milestone eligibility, which opportunity rows
fire, timing or prerequisites, its risk profile, or its utility consequences. Otherwise
use one meta-action with a `subtype` enum and a `description` argument. Named actions are
more salient to LLM agents, so do not bury a high-leverage action in a subtype list; but
splitting actions with identical dynamics bloats the menu and forces parallel rules for
one mechanism. Test: write each candidate's dynamics rule; same rule up to a free-text
label means one action.
- Split: `launch_venture`, `apply_to_accelerator`, `form_team` and `shut_down_venture`
  each update different factors and gates.
- Collapse: pitching an outlet, auditioning, submitting to a gallery and applying to a
  residency all "submit work, resolve by channel tier", so they become one
  `submit_creative_work(channel, tier, hours)`.

**Keep operator form and container kind apart.** The *operator form* is the shape of one
choice; the *container kind* (section 4) is how several choices share one step.

| Operator form | Use | Example |
|---|---|---|
| `selection` | one option or a subset from a finite set | choose aggressive pricing |
| `allocation` | a bounded resource split across operators | 20 hrs/week on research |
| `parameterized` | an operator with typed or generated arguments | talk to a professor (target, topic); launch a startup |

Surface verbs like "query", "communicate" or "create" are labels over operators with
different payloads, not separate primitive classes.

**Put open-endedness in the payload.** Prefer typed arguments, then generated text.
Use the `freeform` container only when the payload truly cannot be constrained. Document
which transition families each operator can trigger, so the prompt and the calibration
checks stay aligned.

### Who updates each factor

Propose an owner for every factor, explain why, and let the designer approve or change it.
The LLM owns judgment-heavy evolution and the world's decisions; code owns simple exact
mechanics. These are usually code:

| Factor kind | Owner | Update mode | Why |
|---|---|---|---|
| step counter, age, `sim_day` clock | `engine` | `delta` (+1) | trivially deterministic |
| pure-formula metric (`net_worth`, `runway_months`) | `derived` | `derived` | one canonical formula |
| random exogenous draw the designer wants random | `engine` | `set` | deliberately outside the benchmark's judgment |
| buffer row recorded after the LLM judges (append an offer) | `engine` | `append` / `replace` | bookkeeping after a typed row |
| terminal score from a typed row the prompt emits | `engine` | `set` | the engine commits the prompt's judgment |
| per-episode trait | `engine` | `fixed` | constant set at initialization |

Record the approved split and any deliberate exceptions in `design_proposal.md`.
The prompt contract must match it: `delta` factors receive changes, `absolute`/`set`
factors receive new values, list buffers are usually engine-owned, and the prompt never
emits fixed, derived or engine-owned factors.

Give every engine-owned factor one obvious code home:

| Layer | Answers | May change state? |
|---|---|---|
| `validation.py` | is this action legal and well formed? | no |
| `updates/` | what must code do exactly? | yes |
| dynamics prompt | what needs judgment? | LLM-owned factors only |

Start with `updates/common.py`; when it grows, split into `updates/<factor_family>.py`,
named after the factors it owns (`career_planning` has `academic_lifecycle.py` for
enrollment factors and `positions.py` for `active_positions`). Use one function per factor
unless several are inseparable. One cross-factor module is fine when one typed payload
writes several factors (`career_planning/updates/effects/`). Keep `plugin.py` as hook
wiring only, keep validation pure, and avoid catch-all "checks" folders.

## 2. Design process

- **Widen, then prune.** Start each phase with 10–20+ candidates, select, merge with what
  exists, then prune hard over later passes.
- **Defer, never delete.** Keep every candidate you did not use, in two lists:
  *Deferred* (open; why, and what would trigger a revisit) and *Considered but excluded*
  (closed; "captured by X" or "dropped because Y"). This is the audit trail and the
  expansion list, and it stops old debates from restarting.
- **Record rationale, not just decisions.** "Replaced `investor_perception` [0, 1] with
  `investor_reaction_markup` (%) because the score connected to no other factor" is useful;
  "changed investor_perception" is not.
- **Resolve tensions explicitly** (one factor or two, scalar or structured, shared or
  per-entity, static or dynamic) with a stated principle.
- **Surface what is missing.** After each pass, list factors the design does not model,
  by priority, and let the designer decide. Ask rather than decide silently; present
  options with pros and cons.
- Keep the working design in `design_proposal.md`
  ([template](../templates/design_template.md)) and a session log next to it
  ([design-session-log.md](design-session-log.md)). The `.md` is the source of truth.

**Documenting a factor in the proposal:** name in backticks; type and range
(`float [0, 1]`, `enum {A, B, C}`, `int, 0–5000`); what it captures and how it relates to
other factors and actions; notes on special behavior ("N/A until `ma_status` = DONE").
Add a calibration rubric only to abstract scores, never to dollars, percentages, counts,
months or ratios. Use 4–5 bands, each a one-word label and one sentence that describes the
situation:

```
- **Calibration:**
  - 0.0–0.2 — Hostile. The board openly opposes the CEO's strategy.
  - ...
```

## 3. `state.yaml` reference

Top-level keys:

| Key | Contents |
|---|---|
| `domain` | `name`, `display_name`, `episode_length` (required), `step_unit` (shown to the agent), `step_labels` (one name per step, passed to the dynamics LLM), `dynamics: {mode, llm_prompt}` |
| `groups` | list of `{name, description, visibility}`. Groups organize factors; they never imply an owner or update mode |
| `factors` | list of factors (table below) |
| `outcomes` | optional terminal outcomes, each `{name, description, tiers: [{below, value, label}]}`; shown to the dynamics LLM through `{{OUTCOME_REFERENCE}}` |
| `delta_guard` | optional per-step caps for LLM deltas: `default_max_step_delta`, `group_max_step_delta`, `exogenous_max_step_delta`, `min_level`, `response_min_levels` (as in `career_planning`) |

There is no separate per-environment manifest; canonical file names identify the rest.
Template: [state_template.yaml](../templates/state_template.yaml).

Factor keys:

| Key | Meaning |
|---|---|
| `name` | Unique key. The dynamics engine, prompt reference, clipping and visibility all key on it. |
| `group` | Group name. |
| `type` | `continuous` (default), `integer`, `enum`, `bool`, `string`, `text`, `record`, `list`, `dict`. |
| `range` / `values` | `[lo, hi]` for numbers; allowed choices for an enum. |
| `description` | What the values mean and how far the factor can move in a step. The dynamics LLM sees it. |
| `calibration` | Anchors for the prompt reference: a list of `[value, label]` pairs. |
| `init: {value: ...}` or `default` | Value used when a bank state omits the factor. |
| `required`, `nullable` | Default `true`; `nullable: true` allows null. |
| `element_schema` | Fields of a record, or of each list item. |
| `value_range` | Clip range for every number in a `dict` factor (default [0, 1]). |
| `dynamics` | Who updates it: `dynamic` (LLM delta), `exogenous` (outside condition, LLM delta), `engine` / `engine_controlled` / `postprocess` (code), `fixed`, `outcome_resolver`. |
| `update: {mode, owner}` | The alternative form. `mode`: `delta`, `absolute`, `set`, `append`, `merge`, `replace`, `derived`, `fixed`, `resolver`, `engine`. `owner`: `llm`, `code`, `engine`, `plugin`, `resolver`, `derived`, `any`. Optional `clamp` and `spec` (plain-language rule for engine code). |
| `absolute: true` | The LLM writes the new level, not a change. |
| `ratchet: true` | Never decreases. |
| `max_step_delta`, `first_step_max_step_delta` | Largest change per step (the second applies at step 1 only, for a factor whose start is a guess). |

Group visibility: `visibility: {llm_agents: hidden}` hides a group from the agent;
`{dynamics_prompt: hidden}` hides it from the dynamics LLM (nfl_head_coach's `trace`
group sets both). The `outcomes` group is always hidden from the agent.

A factor from `career_planning` (abridged):

```yaml
- name: cumulative_gpa
  group: academic
  type: continuous
  range: [0.0, 4.3]
  description: Overall GPA on the [0, 4.3] scale (A+ = 4.3, A = 4.0, A- = 3.7). ...
  dynamics: dynamic
  absolute: true            # the LLM writes the new GPA, not a change
  max_step_delta: 0.3
  first_step_max_step_delta: 0.8
  calibration:
  - [2.0, Bad. Well below typical performance; limited options]
  - [3.7, Solid. Reasonable GPA, but not a standout academic signal]
```

Engine behaviors that are easy to miss:

- **Use `name:`, not `id:`.** Schema validation accepts `id`, but the dynamics engine
  skips any factor without `name`.
- **Pick one ownership form per file.** Use `dynamics:` (as in `career_planning`) or
  `update: {mode, owner}` (as in `nfl_head_coach` and the template). The dynamics engine
  treats a factor as engine-owned, and ignores LLM writes to it, only when `dynamics:` is
  `engine` / `engine_controlled` / `postprocess` or `update.owner` is `engine` or
  `derived`. A top-level `owner:` key, or `update.owner: code` / `plugin`, is read
  by schema checks but not by the dynamics engine.
- **`fixed` versus `engine`.** `dynamics: fixed` factors are left out of the dynamics
  prompt and reset to their old value after every step (by the default
  `finalize_transition_state`). Use `engine` for a constant the
  dynamics LLM must still see. `update: {mode: fixed}` alone does neither.
- **Unranged numbers are clamped to [0, 1].** A continuous factor with no `range` is
  clamped to [0, 1], and so is an integer factor without one whenever the LLM writes it.
  Give money, counts and other natural units an explicit range.
- **Exogenous factors move slowly.** A continuous `dynamics: exogenous` factor moves at
  most 0.05 per step unless you set `max_step_delta` (or
  `delta_guard.exogenous_max_step_delta`). `delta_guard` caps apply only to
  `dynamics: dynamic` factors.
- **Some groups are left out of the prompt reference.** `{{STATE_FACTOR_REFERENCE}}`
  omits groups named `outcomes`, `opportunity_buffers`, `accomplishments` and
  `test_scores`, and labels each factor's owner from its `dynamics:` key (`dynamic` when
  absent, so factors written in the `update:` form all show as `dynamic`).
- **Spell a dict factor `type: dict`.** The dynamics engine accepts a dict value for
  `dict` or `object` factors only, and `value_range` clipping applies only to `dict`.
- **List cleanup is environment code.** A `collection:` block (for example
  `expire: {field: expires_at_step, op: lte_step}` in `career_planning`) is read by that
  environment's `updates/state_ops.py`, not by the core runtime.

## 4. `action.yaml` reference

Top-level keys: `domain`, `groups`, `parameters`, optional `budgets`,
`global_constraints` (plain-language rules listed for the agent; the engine
does not enforce them, so check hard rules in `validation.py`), `validation_extensions` and
`pre_validation_extensions` (`module:function` hooks, module relative to the environment
folder), and `reject_unknown_action_keys` (default `true`: an action key that
`action.yaml` does not declare is an error; `false` drops it, as `startup` does).

**Groups (containers).** Each group has a `name` and a `kind`:

| Kind | Use |
|---|---|
| `resource_allocation` | operators share a budget; `budget: {limit, unit}` caps the sum of the group's values (or `limit_factor` reads the cap from a state factor; `hard: false` only warns) |
| `parameter_set` (default) | several settings chosen at once |
| `choice` | one finite top-level choice |
| `event_list` | zero or more one-off operator invocations |
| `record_list` | repeated structured payloads |
| `freeform` | escape hatch; avoid |

Only `resource_allocation` budgets change validation; the other kinds document the shape.
Add a new kind only when none of these fits.

**Parameters.** Declare them in the top-level `parameters` list with `parameter_group`
(`group` also works), or inline under a group's `parameters` (as in `nfl_head_coach`).
Template: [action_template.yaml](../templates/action_template.yaml).

| Key | Meaning |
|---|---|
| `name`, `description` | |
| `type` | `continuous`, `integer`, `enum`, `bool` (checked against `range` / `values`); `structural` (a one-off action with `arguments`); `parameterized` / `parameterized_list` (a dict, or list of dicts, with `hours` plus arguments) |
| `range`, `values`, `default`, `unit` | |
| `arguments` | for structural actions: `{name, type, values, range, required, required_if, max_length}`; argument types `integer`, `continuous`, `string` (500 characters unless `max_length`), `bool`, `list`, `enum` |
| `availability` | `always`, or `{steps, when: "gpa >= 3.5", unless: [...], requires_state: {...}}` |
| `constraints` | `disables`, `disables_all_except`, `exclusive_with` |
| `operator_form` | `selection` / `allocation` / `parameterized`; documentation only, not read by the engine |

**The submitted action** is nested by group, `{group_name: {parameter: value}}`.
Structural actions sit in their group as a list of `{"name": ..., "args": {...}}` items;
the group named `structural` uses the key `structural_actions`. This list form is what
the agent prompt teaches and what templates use. The validator also accepts bare names,
flat items (`{"name": ..., "hours": 10}`) and a `{name: args}` dict, and passes the shape
through unchanged, so never read an event group by hand in `validation.py` or a plugin:
call `fuzzy_bench.runtime.action.extract_structural_actions_list(action, cfg)`, which
returns `(name, args)` pairs for every accepted shape. Code that reads only one shape
lets the other through unchecked (for example, a promotion that is never charged).
Example from the template:

```json
{"allocation": {"invest_in_capability": 60, "conserve_resources": 40},
 "settings": {"operating_mode": "balanced"},
 "events": [{"name": "trigger_external_review", "args": {"target_tier": "selective"}}]}
```

**Domain rules** that depend on the state go in `validation.py`, wired through
`validation_extensions`; the engine has already checked types, ranges, budgets and
availability. Extra keys that only your environment code reads are allowed:
`career_planning` declares `state_ops` (for example `remove_selected_row` for the offer an
agent responds to) and applies them in its `updates/state_ops.py`.

## 5. `utility.yaml` reference

Write `utility.yaml` only when the benchmark has an explicit objective. Keep the terminal
outcome, ongoing side objectives and any hard terminal eligibility gates as separate terms.

| Key | Contents |
|---|---|
| `domain` | environment name |
| `shared` | named terms: each a `formula`, or `computed_by: module:function` for Python code called as `fn(state, trajectory, include_terminal=...)`. Code terms run first, so formula terms can use them. |
| `personas` | list of `{name, display_name, description, vague_goal, formula}`. `formula` uses state factors and shared terms; `vague_goal` (else `description`) is the goal shown to the agent. |

Formulas allow numbers, factor names (`a.b` looks inside dicts; a missing or non-numeric
value counts as 0), `+ - * / **`, parentheses, `A if test else B` (one comparison per
test), and `sqrt`, `exp`, `mean`, `max`, `min`, `norm(x, lo, hi)`,
`log_norm(x, floor, cap)`. `fuzzy-bench build validate` rejects unknown names.
`--utility NAME` picks a persona here; `--persona NAME` picks a key in the initial-state
bank ([initial-states.md](initial-states.md)). Template:
[utility_template.yaml](../templates/utility_template.yaml).

## 6. Review checklist

For each factor:

1. **Redundant?** Derivable from other factors? Drop it or keep only the bottleneck.
2. **Entangled?** Can coupled factors split into independent subsystems?
3. **Concrete?** Natural units where possible.
4. **A description, not a choice?** Rename or move it to the actions.
5. **On cadence?** Changes meaningfully each step.
6. **Already captured?** Note the mapping and drop the new one.
7. **Needed?** At least one action or future state depends on it.
8. **Rubric?** Abstract scores only.
9. **Owner decided?** LLM, engine or derived, approved by the designer; clocks and
   bookkeeping are never left to the LLM (a drifting horizon is the usual symptom).

For each action:

10. **Distinct dynamics?** Otherwise fold it into a meta-action with `subtype` and
    `description`.
11. **Form and container?** Operator form and container kind chosen separately.
12. **Typed?** Free text that keeps naming the same few cases should become an enum.

Before moving on, run `fuzzy-bench build validate NAME`.
