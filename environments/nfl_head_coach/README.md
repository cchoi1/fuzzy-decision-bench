# NFL Head Coach

The design (who decides, what they optimize, cadence, horizon and the engine/LLM split) is in
[design_proposal.md](design_proposal.md).

## File map

| Location | Responsibility |
|---|---|
| [design_proposal.md](design_proposal.md) | The design: decision-maker, objective, cadence, horizon, engine and LLM responsibilities |
| [state.yaml](state.yaml), [action.yaml](action.yaml), [utility.yaml](utility.yaml) | State schema, offseason action schema, per-case `rings_<case>` objectives |
| [dynamics.yaml](dynamics.yaml) | One `unified_dynamics` LLM phase |
| [dynamics/prompts/main.md](dynamics/prompts/main.md) | Dynamics prompt |
| [dynamics/output_schema.py](dynamics/output_schema.py) | Dynamics response format and output contract |
| [init.yaml](init.yaml) | Initial-state sampling spec and opening archetypes |
| [plugin.py](plugin.py) | Lifecycle: engine-owned offseason before the LLM call, end-of-season bookkeeping after it |
| [scripted_reference.py](scripted_reference.py) | Lower-bound policy: the same conservative action every season |
| [updates/common.py](updates/common.py) | Action/state key constants, offseason context, contract, roster and tenure helpers |
| [validation.py](validation.py) | Cap-legality and roster-reference checks (`validation_extensions` in action.yaml) |
| [updates/action_helpers.py](updates/action_helpers.py) | Reading grouped action rows |
| [updates/cap_rules.py](updates/cap_rules.py), [updates/cap_engine.py](updates/cap_engine.py) | Cap reservation and extension pricing; cap space, dead cap and rollover |
| [updates/offseason.py](updates/offseason.py) | Star moves, coordinator moves and acquisition rolls |
| [updates/random_rolls.py](updates/random_rolls.py) | Named, seeded RNG substreams |
| [eval_cases.yaml](eval_cases.yaml) | Dynamics calibration cases |
| [state_init/](state_init/) | Frozen bank of the five synthetic openings |

## Evaluation

[environments/nfl_head_coach/benchmark/manifest.yaml](benchmark/manifest.yaml) lists
the five cases and seeds run by `fuzzy-bench eval nfl_head_coach`;
[environments/nfl_head_coach/benchmark/bounds.yaml](benchmark/bounds.yaml) sets the
scripted lower bound and the released upper bound. Each case is normalized between the two bounds,
then the cases are averaged. The privileged (code-reading) upper-bound search is a coding agent
that reads this environment's code and plays sessions through
`python -m fuzzy_bench.cli.interactive_episode` (`init` / `show` / `step` / `fork` / `list`),
keeping the best complete attempt; `fuzzy-bench eval nfl_head_coach upper-bound` runs it.
`init --env nfl_head_coach --persona <case> --seed <k>` takes the utility (`rings_<case>`) and the
dynamics settings from the manifest. Calibration and historical replays are in [validation/](../../validation/README.md).
