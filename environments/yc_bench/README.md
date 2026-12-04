# YC-Bench

The design (who decides, what they optimize, cadence, horizon and the engine/LLM split) is in
[design_proposal.md](design_proposal.md).

## File map

| Location | Responsibility |
|---|---|
| [design_proposal.md](design_proposal.md) | The design: decision-maker, objective, cadence, horizon, engine and LLM responsibilities |
| [state.yaml](state.yaml), [action.yaml](action.yaml), [utility.yaml](utility.yaml) | State schema, command-batch action schema, outcome fields |
| [dynamics.yaml](dynamics.yaml) | One `unified_dynamics` LLM phase |
| [dynamics/prompts/main.md](dynamics/prompts/main.md) | Dynamics prompt |
| [plugin.py](plugin.py) | Lifecycle: deterministic observations and post-step normalization |
| [agent_prompt_extras.py](agent_prompt_extras.py) | Command-batch checklist and example for the shared agent prompt |
| [validation.py](validation.py) | Command-batch validation rules |
| [updates/clock.py](updates/clock.py) | Simulation-clock helpers |
| [updates/observations.py](updates/observations.py) | Read-only command results shared by every interface |
| [updates/state_normalization.py](updates/state_normalization.py) | Post-step state normalization |
| [harness/](harness/) | Adapters for the upstream CLI harness: `run_command` executor, prompt and tool-calling agent |
| [calibration/](calibration/README.md) | Smoke and adversarial dynamics checks (`eval_cases.yaml`) and their runner |
| [state_init/](state_init/) | Frozen initial states from upstream seeds |

## Evaluation

The upstream model panel over seeds 1-3 and the ranking comparison with the Python simulator
run from [validation/yc_bench/validate.sh](../../validation/yc_bench/validate.sh)
(`--run` for the paid sweep); the protocol and analysis are in
[validation/](../../validation/README.md). Dynamics calibration checks are
in [calibration/](calibration/README.md).
