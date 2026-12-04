# Build your own environment

An environment is one folder, and it is not part of the `fuzzy_bench` package. Put it in
`environments/<name>/` to add it to this benchmark, or keep it in a folder of your own and list
that folder in `FUZZY_BENCH_ENVS` (for example `FUZZY_BENCH_ENVS=~/my_envs fuzzy-bench eval my_env plan`).
The engine finds it by folder name. Its code never names its own package, so the folder works
from either place: Python files import each other with relative imports (`from .common import x`),
and hooks in `action.yaml` and `utility.yaml` name a module relative to the folder
(`validation:check_rules`). Code outside the environment gets a module with
`fuzzy_bench.runtime.loader.import_env_module("<name>", "updates.common")`. The steps below take you from an empty scaffold
to a runnable, validated environment. [CONTRIBUTING.md](../CONTRIBUTING.md) has the full design
guidance and the checklist for adding one to the benchmark.

1. **Scaffold** a minimal runnable environment:

   ```bash
   fuzzy-bench build scaffold my_domain
   ```

   This writes the canonical outline (see [Environment layout](#environment-layout)):
   `design_proposal.md`, `state.yaml`, `action.yaml`, `utility.yaml`,
   `init_decomposition.md`, `init.yaml`, `state_init/init_states.yaml` (a
   one-state placeholder bank), `dynamics.yaml`, `output_contract.yaml`,
   `dynamics/prompts/main.md`, `updates/` (`__init__.py`, `common.py`),
   `validation.py`, `eval_cases.yaml`, `README.md`, `__init__.py`, `plugin.py` and
   `scripted_reference.py`.

2. **Design before building.** Fill in `design_proposal.md`: who decides, what they optimize, the step cadence and horizon,
   what is out of scope, and which judgments the LLM owns versus deterministic
   code. `career_planning` and
   `nfl_head_coach` are complete worked examples, and
   the [env-builder skill](SKILL.md) has the workflow, templates and
   reference guides (it also works as a skill for coding agents).

3. **Write the schemas and the dynamics prompt.** Replace the placeholder
   factors in `state.yaml`, the action interface in `action.yaml` and the
   objectives in `utility.yaml` (a `shared:` map of named terms plus a
   `personas:` list, each with a `formula`). For initial states, write the
   sampling recipe in `init.yaml` and generate the frozen bank with
   `fuzzy-bench build freeze-bank <name> --per-persona N`, which writes
   `state_init/init_states.yaml` (a top-level key per persona with a list of
   complete states) and `state_init/manifest.json` (see the
   [state initialization guide](references/initial-states.md)). Put exact
   bookkeeping (clock, budgets, eligibility) in `updates/`, call it from the
   hooks in `plugin.py`, and put contextual judgments in
   `dynamics/prompts/main.md`. `scripted_reference.py` is the lower-bound
   policy.

   "Persona" means two things on the command line: `--persona` picks a key in
   the initial-state bank (a starting situation), and `--utility` picks a
   persona in `utility.yaml` (the objective the episode is scored on).

4. **Validate the contract.** This checks every schema and resets the
   environment with no-op dynamics, with no API calls:

   ```bash
   fuzzy-bench build validate my_domain
   ```

5. **Step it without an LLM** to check the engine-owned mechanics. An action
   is nested by group, `{group: {param: value}}`; the scaffold's `action.yaml`
   has one group, `decisions`, with one parameter, `decision`. `default` is the only
   persona in the scaffold's placeholder bank; after `freeze-bank`, pass one of your
   bank's personas instead (an unknown persona is an error):

   ```python
   from fuzzy_bench.runtime.env import MDPEnv

   env = MDPEnv("my_domain", persona="default", utility_persona="default", dynamics_mode="noop")
   env.reset()
   state, reward, done, info = env.step({"decisions": {"decision": "act"}})
   ```

   Or run a whole episode with the lower-bound policy and no API calls:

   ```bash
   fuzzy-bench episode --env my_domain --persona default --agent scripted_reference --dynamics-mode noop
   ```

6. **Run a real episode** with an LLM agent and LLM dynamics (paid):

   ```bash
   fuzzy-bench episode --env my_domain --persona default --utility default \
     --agent llm_policy --agent-model MODEL --dynamics-model MODEL --max-steps 2 --save traces/smoke/my_domain.json
   ```

7. **Calibrate the dynamics** on the cases in `eval_cases.yaml` (dev split while
   tuning, held-out split once frozen) with
   `fuzzy-bench calibrate --env my_domain --split dev --save traces/calibration/my_domain.json`.
   Add `--dynamics-mode noop` first to check that every case loads and runs
   without API calls. Cases are split into `dev:` and `heldout:`, and a case's
   `state` replaces the reset state entirely, so give a complete state or
   omit it. See `environments/career_planning/calibration/` for a complete harness.

8. **Add an evaluation manifest** so the shared launcher can sweep it: create
   `environments/my_domain/benchmark/manifest.yaml` (cases, seeds, dynamics model) with a
   `run:` section, and `environments/my_domain/benchmark/bounds.yaml`. The launcher discovers
   every environment whose manifest has a `run:` section; check that
   `fuzzy-bench eval my_domain plan` resolves.

9. **Open a pull request** following [CONTRIBUTING.md](../CONTRIBUTING.md).

## Environment layout

Every environment folder follows one outline, which `fuzzy-bench build scaffold`
writes and each environment's `README.md` maps:

```text
environments/<env>/
  __init__.py
  README.md                 file map and evaluation
  design_proposal.md        decision-maker, objective, cadence, horizon, tradeoffs, open questions
  state.yaml                state factors
  action.yaml               action interface and the validators it names
  utility.yaml              objectives (personas)              optional
  dynamics.yaml             phase pipeline                     optional: one implicit LLM phase
  dynamics/prompts/main.md  the dynamics prompt
  dynamics/output_schema.py dynamics response_format           optional
  output_contract.yaml      structured side outputs            optional
  init_decomposition.md     initial-state archetypes           optional
  init.yaml                 recipe for sampling initial states  optional with a frozen state_init/ bank
  state_init/               the frozen initial states evaluation uses
  eval_cases.yaml           dynamics calibration cases         optional
  calibration/              dev-split calibration cases and runner  optional
  plugin.py                 Plugin: engine hooks around each step  optional: no-op hooks
  scripted_reference.py     lower-bound policy                 optional: needed for a lower bound
  agent_prompt_extras.py    additions to the shared agent prompt  optional
  updates/                  code engine rules specific to this environment, one module per domain
  validation.py             extra action checks named by action.yaml (a package in career_planning)
  benchmark/manifest.yaml   the reported runs: cases, seeds, dynamics model   optional: needed for `fuzzy-bench eval`
  benchmark/bounds.yaml     lower- and upper-bound settings                   optional
```
