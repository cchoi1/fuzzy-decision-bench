"""The engine: everything that reads an environment's config files and runs it.

- `env.py`: `MDPEnv`, which runs an episode: reset, then one step at a time.
- `plugin_base.py`: the base class for each environment's plugin (its hooks
  around each step) and the phase list in `dynamics.yaml`.
- `state.py`: `state.yaml`: factor types, value checks, who may see which groups,
  and the clip/ratchet/fixed rules applied after each step.
- `initial_state.py`: the first state of an episode, from the frozen bank or `init.yaml`.
- `action.py`: checks each action against `action.yaml`.
- `dynamics.py`: asks the dynamics model for the next state.
- `output_contract.py`: checks the structured side output an LLM phase returns
  (`output_contract.yaml`).
- `utility.py`: the utility score from `utility.yaml`.
- `issues.py`: how a problem is reported (`ValidationIssue`).

Import from the modules directly, for example `from fuzzy_bench.runtime.env import MDPEnv`.
"""
