# Career planning

The design (who decides, what they optimize, cadence, horizon and the engine/LLM split) is in
[design_proposal.md](design_proposal.md).

## File map

| Location | Responsibility |
|---|---|
| [design_proposal.md](design_proposal.md) | The design: decision-maker, objective, cadence, horizon, engine and LLM responsibilities |
| [state.yaml](state.yaml) | State factors, groups, offer semantics and academic lifecycle settings |
| [action.yaml](action.yaml) | Action schema and the validation hooks it names |
| [utility.yaml](utility.yaml) | Per-persona utility objectives and the shared wellbeing terms |
| [output_contract.yaml](output_contract.yaml) | Resolution arrays the dynamics response must return |
| [plugin.py](plugin.py) | `Plugin`: the engine hooks, each a fixed sequence of update phases |
| [scripted_reference.py](scripted_reference.py) | `act()`, the scripted lower-bound policy |
| [agent_prompt_extras.py](agent_prompt_extras.py) | Environment-specific additions to the shared agent prompt |
| [dynamics/prompts/main.md](dynamics/prompts/main.md) | The dynamics prompt |
| [dynamics/output_schema.py](dynamics/output_schema.py) | The output contract loader and the dynamics `response_format` schema |
| [updates/common.py](updates/common.py) | Shared helpers and the lane and name vocabulary |
| [validation/](validation/__init__.py) | Every validator `action.yaml` references (`normalize` pre-validation hooks; academic, activity and offer rules) |
| `updates/<domain>.py`, `updates/effects/`, `updates/evidence/` | Academic lifecycle, positions, offers, projects, ventures, evidence logging, response checks and the other update phases |
| [state_init/](state_init/README.md) | The frozen seven-state evaluation bank, the personas and the bank generator |
| [eval_cases.yaml](eval_cases.yaml) | Generic calibration cases |
| [calibration/](calibration/README.md) | Dynamics calibration on the dev split: `dynamics_cases_dev.yaml`, the tuning pass `run.sh`, dev rollouts |

## Evaluation

The reported cases, dynamics model and normalization bounds are in
[environments/career_planning/benchmark/](benchmark/manifest.yaml). Dynamics
calibration (dev split) is in [calibration/](calibration/README.md); the held-out validation
(test split, human study) is in
[validation/](../../validation/README.md).
