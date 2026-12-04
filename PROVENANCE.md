# Provenance

This file maps each benchmark in the release to the protocol and frozen
artifacts behind the paper's reported results.

## Versions

- **`v1.0-paper`** is the code the paper evaluated, with behavior-preserving
  cleanup for release. Use it to reproduce a reported number.
- **Later versions** may clean up code without changing behavior. Any change to
  dynamics prompts, utilities, thresholds, validation, initial states or engine
  updates gets a new version and its own evaluation. Scores from such a version
  aren't comparable to `v1.0-paper`.

Runtime file names carry no version numbers; git tags identify each version.
Where a shipped file differs from the file the evaluated runs read, the
section below says how and why.

## Layout

Each benchmark is `environments/<env>/`. Its reported protocol (cases, seeds,
dynamics model) is `benchmark/manifest.yaml` and its normalization references
are `benchmark/bounds.yaml`. The engine is `fuzzy_bench/runtime/`. The policy
roster and agent settings shared by every environment are in `models.yaml`.
Held-out validation for each environment runs through
`validation/<env>/validate.sh`.

## Policy models and seeds

The main results cover 11 policy models, all at high reasoning effort,
temperature 0: GPT-6.2 Astra, GPT-6.2 Sol, Claude Opus 5.5, Claude Fable 5.2,
Claude Sonnet 5.5, Gemini 4 Neon, Gemini 4 Carbon, Kimi K3.1 Pro, GLM-5.3,
DeepSeek V4 Pro and Qwen4-Max. Model identifiers and agent settings are in
`models.yaml`.

Career Planning and NFL are run on seeds 0, 1 and 2; the paper reports each
cell as the mean of the three per-seed normalized values. Startup is run and
scored at seed 0.

## Reproduction check

`validation/replay_recorded.py` replays a paper trace through this release with
the trace's recorded dynamics replies in place of the model (no API calls), and
compares every step's state, the dynamics prompts and the final utility. On
548 paper traces (Career Planning 175, NFL 161, Startup 42 from seven models)
every state and final utility matches.

Two behaviors were aligned with the evaluated engines in the process:

- Startup drops action keys that `action.yaml` does not declare, as its
  evaluated engine did, instead of rejecting the action
  (`reject_unknown_action_keys: false` in its `action.yaml`).
- Career Planning lists the fields of a `respond_to_opportunity` action in a
  fixed order. In the evaluated code that order depended on Python's hash seed;
  prompt content is unchanged.

A live rerun on this release (Claude Sonnet 5.5 and GPT-6.2 Sol, seed 0, all
reported cases) is consistent with the paper's runs within per-episode noise.

## Career Planning

- **Protocol** (`environments/career_planning/benchmark/manifest.yaml`):
  7 cases, seeds 0-2, 15 quarterly steps; GPT-6.1 Sol dynamics at medium
  reasoning effort, temperature 0.
- **Cases:**
  - `aspiring_researcher__academic_researcher__init0`
  - `social_connector__consulting_career__init1`
  - `creative_artist__creative_career__init1`
  - `well_rounded_achiever__finance_career__init0`
  - `policy_civic_student__pre_law__init1`
  - `premed_health_sciences__pre_med__init1`
  - `competitive_stem_student__tech_optimizer__init1`
- **Initial states:** `state_init/`, the default bank. It keeps only the 7
  evaluated states, each at its original index with its original values and
  random-number behavior. The evaluated runs read a larger bank that also held
  unreported states; the 7 shipped states are identical to their entries there.
- **Robustness ablation** (Section 7): the same 7 cases and 11 policy models
  at seed 0, with Claude Opus 5.5 dynamics.

## NFL Head Coach

- **Protocol** (`environments/nfl_head_coach/benchmark/manifest.yaml`):
  5 cases, seeds 0-2, up to 10 seasons; GPT-5.5 dynamics at medium reasoning
  effort, temperature 0; utility `rings_<case>`, expected Super Bowl titles.
  Each case is normalized between the scripted reference and the upper bound,
  then the five cases are averaged.
- **Cases** (all at init index 0): `generational_core_qb`,
  `generational_core_defensive`, `balanced_contender`, `young_and_cheap`,
  `new_hc_into_rebuild`.
- **Dynamics prompt:** released as `main.md`, byte-identical to the evaluated
  prompt file (`v11.md`).
- **Initial states:** the evaluated bank also held one unreported opening
  (`cap_hell`). The release removes it; the five reported openings are
  identical to their evaluated entries.
- **Missing traces:** the GLM-5.3 and DeepSeek V4 Pro NFL trajectories were
  not kept; they are not on the trajectory website.
- **Historical replay:** the ten real tenures used for validation are in
  `validation/nfl_head_coach/`.

## Startup Founding

- **Protocol** (`environments/startup/benchmark/manifest.yaml`):
  6 openings, seed 0, 36 monthly steps; staged GPT-6.1 Sol dynamics at medium
  reasoning effort (execution, commercial and capital stages each month, then
  valuation at the end); utility: business value created.
- **Cases:** `research_lead_post_training`, `voice_infra_founders`,
  `district_science_program`, `open_source_maintainer_enterprise`,
  `commerce_platform_squeeze`, `simulation_founders`.
- **Prompts.** During evaluation, the prompt files held alternative blocks
  that a switch kept or dropped, and every evaluated run used the default
  setting. The release ships the prompts already rendered with that setting:
  rendering the evaluated files with the default setting reproduces the
  released files byte for byte, so the text the model sees is identical.
  The engine code behind those switches likewise keeps only the default path.
  The `judged_flows` funnel ablation is not in this release; it was not used
  for reported scores.
- **Real-company replay:** `validation/startup/replay/`.

## YC-Bench controlled validation

- **Protocol** (`validation/yc_bench/validate.sh`): 8 policy models,
  seed-matched initial states 1-3, scored at day 90; GPT-5.5 dynamics at
  temperature 0 and medium reasoning effort.
- **Prompt and initial states:** identical to the evaluated files.
- **Rank correlation:** model ranks come from unrounded run means.

## Trajectories

The paper's seed-0 trajectories are browsable at
[https://cchoi1.github.io/fuzzy-decision-bench/](https://cchoi1.github.io/fuzzy-decision-bench/).
