# [Environment Name] - Design Proposal

Last updated: [YYYY-MM-DD]

## 1. Framing

- **Decision-maker:** [who acts]
- **Objective:** [what good performance means]
- **Cadence / horizon:** [e.g. monthly for 18 months]
- **Episode boundary:** [what ends the episode]
- **Why this is an interesting benchmark:** [what a good policy must trade off]

### Representative trajectories

- **Good:** [short narrative]
- **Mediocre:** [short narrative]
- **Failure / exploit:** [short narrative]

### Assumptions

- [assumption]

### Out of scope

- [excluded detail and why]

## 2. Candidate Space

### Candidate state factors

| Candidate | Keep / defer / exclude | Path to utility | Rationale |
|---|---|---|---|
| `[factor]` | `keep` | [direct / via `[factor]` / gates `[action]` / observed as `[obs]`; none → exclude] | [why] |

### Candidate actions

| Candidate | Keep / defer / exclude | Rationale |
|---|---|---|
| `[action]` | `keep` | [why] |

### Candidate outcomes / exogenous forces / buffers

| Candidate | Kind | Keep / defer / exclude | Rationale |
|---|---|---|---|
| `[item]` | `[outcome/exogenous/buffer]` | `keep` | [why] |

## 3. Current Working Design

### Proposed ownership split

| Owner | Factors / responsibilities | Rationale |
|---|---|---|
| `llm` | [judgment-heavy factors] | [why LLM judgment is needed] |
| `engine/code/derived` | [exact mechanics / bookkeeping / derivations] | [why code is better] |

### State factors

| Factor | Type | Role | Timescale | Owner | Why it exists |
|---|---|---|---|---|---|
| `[factor_id]` | `[continuous/enum/list/...]` | `[stock/trait/derived/outcome/...]` | `[fixed/slow/medium/fast]` | `[llm/engine/derived]` | [reason] |

### Action groups

| Group | Kind | Purpose |
|---|---|---|
| `[group]` | `[resource_allocation/parameter_set/event_list]` | [reason] |

### Actions

| Action | Operator form | Container / group | Distinct dynamics? | Main effects / purpose |
|---|---|---|---|---|
| `[action]` | `[selection/allocation/parameterized]` | `[group]` | `[yes/no; subtype of ...]` | [reason] |

### Terminal outcomes / utility

- [objective component]

## 4. Dynamics-Prompt Design

### Evidence the prompt reads

- [state block / history / action / trigger manifest]

### Prompt-owned outputs

- `state_deltas`: [mutable factor families]
- `[typed_array]`: [external trigger family]

### Engine-owned materialization

- [typed output] -> [buffer / durable row / terminal score]

### Engine-side plan

| Module / home | Factors owned | Deterministic contract |
|---|---|---|
| `validation.py` | [none; pure checks only] | [action legality checks named by action.yaml] |
| `[updates/<factor_family>.py]` | `[factor ids]` | [exact deterministic behavior] |
| `[optional state_effects.py]` | `[factors written by one shared typed payload]` | [cross-factor materialization, only if truly needed] |

### Never-emit fields

- [engine-owned, derived, fixed, or otherwise forbidden fields]

## 5. Calibration Plan

### Critical factors

| Factor | Semantics | Main movers | Delta bands / caps | Common failure mode |
|---|---|---|---|---|
| `[factor]` | [meaning] | [actions] | [band] | [risk] |

### First eval pack

- **Smoke:** [what ordinary behavior must work]
- **Counterfactual:** [important fork]
- **Adversarial:** [likely exploit / failure]
- **Trigger coverage:** [every external array that must fire]
- **Trajectories:** [short and long arcs]

## 6. Deferred

- [item] - [why deferred; what would trigger revisiting]

## 7. Considered But Excluded

- [item] - [why excluded]

## 8. Open Questions For The Designer

Factors and tradeoffs the designer did not specify. Move each to Resolved once answered.

- **[factor or tradeoff]** - [why it matters] - proposed default: [default and rationale]

## 9. Resolved Design Questions

- **Ownership split accepted?** -> [approved split and any user-requested moves]
- **[tension]** -> [resolution and rationale]
