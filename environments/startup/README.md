# Startup strategy

The design (who decides, what they optimize, cadence, horizon and the engine/LLM split) is in
[design_proposal.md](design_proposal.md).

## Files

| Location | Responsibility |
|---|---|
| [design_proposal.md](design_proposal.md) | The design: decision-maker, objective, cadence, horizon, engine and LLM responsibilities |
| [state.yaml](state.yaml), [action.yaml](action.yaml), [utility.yaml](utility.yaml) | State schema, management's action schema, terminal utility |
| [dynamics.yaml](dynamics.yaml) | Phase order and engine hooks |
| [output_contract.yaml](output_contract.yaml) | Rows each judgment stage may return |
| [plugin.py](plugin.py) | Lifecycle, public views, monthly phases, terminal scoring inputs |
| [scripted_reference.py](scripted_reference.py) | Deterministic founder playbook used as the lower bound |
| [agent_prompt_extras.py](agent_prompt_extras.py) | Environment-specific additions to the shared agent prompt |
| [dynamics/prompts/](dynamics/prompts/) | Shared, execution, commercial, capital and valuation prompts, loaded by `updates/staged_dynamics.py` |
| [updates/](updates/README.md) | Action handling, product progress, commercial funnel, financing and accounting |
| [validation.py](validation.py) | Rejecting malformed actions, judged rows that break engine rules, and inconsistent states |
| [state_init/](state_init/README.md) | The frozen six-opening evaluation bank |

## Evaluation

The reported cases, dynamics model and normalization bounds are in
[environments/startup/benchmark/](benchmark/manifest.yaml). Historical real-company replays are
in [validation/](../../validation/README.md).
