# Contributing

We welcome new environments, fixes, and leaderboard submissions. This guide
covers the three most common contributions:

1. [Adding a new environment](#adding-a-new-environment)
2. [Changing an existing environment](#changing-an-existing-environment)
3. [Submitting leaderboard results](#submitting-leaderboard-results)

See [Pull request process](#pull-request-process) for how PRs are reviewed and
merged. Before opening a large PR, open an issue that describes the domain or
change. That way we can
agree on scope before you invest in calibration.

The README's "Build your own environment" section is a step-by-step quickstart.

## Setup

```bash
python -m pip install -e .
fuzzy-bench build validate <env>   # API-free; must pass before any PR
```

## Adding a new environment

An environment is a self-contained folder under `environments/<name>/`.
The engine discovers it by name, so no central registry needs editing.

### 1. Scaffold

```bash
fuzzy-bench build scaffold my_domain
```

This creates a minimal runnable skeleton in the canonical environment outline
(the "Environment layout" section of [env-builder/README.md](env-builder/README.md) marks which files are optional):

| File | Purpose |
|---|---|
| `__init__.py` | Package marker |
| `README.md` | What the environment models, its file map and the evaluation evidence |
| `design_proposal.md` | The design: who decides, what they optimize, cadence and horizon, tradeoffs, what is out of scope, which judgments the LLM owns versus the code, and open questions |
| `state.yaml` | State factors: type, range, initialization, and owner (engine or LLM) |
| `action.yaml` | The action interface the agent submits each step, and its validators |
| `utility.yaml` | One or more objectives (personas) scored at episode end |
| `dynamics.yaml` | The phase pipeline: deterministic engine phases and LLM phases |
| `dynamics/prompts/main.md` | The dynamics prompt for LLM-owned transitions |
| `init_decomposition.md` | Initial-state archetypes and the variables sampled for each |
| `init.yaml` | Recipe for sampling initial states (the v1 format) |
| `state_init/init_states.yaml` | A one-state placeholder for the frozen bank. Replace it with `fuzzy-bench build freeze-bank <name> --per-persona N`, which samples `init.yaml` (see `env-builder/references/initial-states.md`); `build validate` fails without a bank |
| `output_contract.yaml` | Typed fields of each dynamics LLM judgment (empty until the dynamics returns rows) |
| `eval_cases.yaml` | Calibration cases, split into dev and held-out |
| `plugin.py` | `Plugin`: engine hooks around each step (rolls, bookkeeping, terminal checks) |
| `scripted_reference.py` | `act()`: the lower-bound policy run by `--agent scripted_reference` |
| `updates/__init__.py`, `updates/common.py` | Code engine rules specific to this environment, starting with environment-wide helpers |
| `validation.py` | Domain validators referenced by `action.yaml` |

`career_planning` and `nfl_head_coach` are complete worked examples. The
authoring skill in `env-builder/` walks through
the full workflow, with templates and reference guides on actions, state
initialization and dynamics calibration. It works as a reading guide for people
and as a skill for coding agents.

### 2. Design principles

- **Model the decision, not the world.** Keep the factors that carry real
  tradeoffs, uncertainty and long-horizon consequences. Leave out the rest.
- **Split ownership deliberately.** Code owns exact mechanics such as the
  clock, budgets, eligibility and bookkeeping. The LLM owns judgments that
  depend on context, such as how a decision lands given everything in the
  state.
- **Prefer numbers over buckets.** Use concrete quantities like dollars, hours
  and counts instead of enum levels wherever the domain allows.
- **Reason backward from strong trajectories.** Pick plausible paths that
  should earn high utility. Name the principles that explain why they work,
  then check that the dynamics reward those principles and not surface
  features such as famous institution names.
- **Freeze the initial states.** Report results on a fixed, versioned bank of
  initial states with a manifest. Don't sample fresh states at eval time.

### 3. Validate the contract

```bash
fuzzy-bench build validate my_domain
```

This checks the state, action, init, dynamics-pipeline, calibration-suite and
output schemas, then resets the environment with no-op dynamics. A PR must
pass it.

### 4. Acceptance checklist

The validator only checks structure. To join the benchmark as a **core**
environment, a PR also needs evidence for each item below, collected in
the environment's `README.md`:

- [ ] **Separates decisions.** In synthetic A/B tests, the clearly better
      action or trajectory gets the higher outcome, both for single steps and
      for whole episodes. Include the cases and results.
- [ ] **Calibrated dynamics.** Show agreement with real-world replays,
      historical outcomes or expert or human judgment on a **held-out** split
      you didn't tune on. Report the dynamics model and its settings.
- [ ] **Realistic bounds.** Include a lower-bound policy and an upper-bound
      search, with traces showing the upper bound isn't exploiting a bug or a
      prompt loophole.
- [ ] **Headroom.** The strongest reference model scores well below the upper
      bound. As a guide, at most about 50–60% normalized.
- [ ] **Reproducible launch.** Add `environments/<name>/benchmark/manifest.yaml` (cases, seeds,
      dynamics model) and `environments/<name>/benchmark/bounds.yaml` so that
      `fuzzy-bench eval <name> plan` resolves.
- [ ] **No private or sensitive data**, and data licenses that permit
      redistribution.

Environments that pass the validator but don't yet have full calibration
evidence can be merged as **community** environments. They're listed
separately and excluded from the headline leaderboard until they meet the
checklist.

## Changing an existing environment

Reported results are tied to tagged versions. PROVENANCE.md records the SHA-256
of each environment's evaluated dynamics prompt and initial-state bank.

- **Changes that don't affect behavior** (refactors, comments, typing) are
  welcome. Show that they don't change behavior: `fuzzy-bench build validate` passes, and
  replaying a fixed action sequence (`--agent action_replay`) through
  deterministic phases gives identical states.
- **Changes that affect behavior** include edits to the dynamics prompt,
  utility, thresholds, validation, initial states or engine updates. These
  create a new environment version. In the PR:
  - say what changes and why, with old and new values;
  - rerun calibration on the held-out split;
  - expect the leaderboard to be rerun before the change ships in a tagged
    release.
- Never modify the `v1.0-paper` tag; results
  from a changed environment are new results with a new version.

## Submitting leaderboard results

1. Run the full protocol for the target version with
   `fuzzy-bench eval <env> models --models <your-model> ...`. Use
   `--dry-run` first to see the resolved settings and estimate cost.
2. Score with `fuzzy-bench eval <env> score`.
3. Open a PR that adds your model's settings to `models.yaml` and
   includes the trace bundle, or a link to it with checksums. Run the released
   environment unmodified; submissions from modified environments can't be
   compared against the leaderboard.

## Pull request process

1. **Open an issue first** for a new environment or any change to environment
   behavior. Small fixes (typos, docs, tests) can go
   straight to a PR.
2. **Work on a branch of your fork** and keep each PR to one purpose: one new
   environment, one behavior change, or one leaderboard submission.
3. **Describe the PR.** For a new environment, go through the acceptance
   checklist and link the evidence (calibration results, bounds, sample
   traces). For a behavior change, give old and new values.
4. **Validation must pass.** `fuzzy-bench build validate <env>` must pass for every
   environment, and each offline `validate.sh` must exit cleanly.
5. **No paid API calls in tests.** Tests must run offline; use no-op dynamics
   or stubbed clients.
6. **Review.** A maintainer reviews every PR. New environments get at least one
   review of the design and the calibration evidence; behavior changes to a
   released environment need maintainer approval and a version bump.
7. **Merge.** Maintainers squash-merge once checks pass and review comments are
   resolved. New environments are merged as **community** environments and
   promoted to **core** when they meet the acceptance checklist.
8. **License.** By contributing, you agree that your contribution is released
   under the repository's MIT license. Only include data you have the right to
   redistribute.

## Code style

- Keep environment packages self-contained. Shared logic belongs in
  `fuzzy_bench/runtime`, with tests.
- Don't put version tags or changelog notes inside prompts. Version identity
  lives in git tags.
- New outputs go under `traces/`, which is gitignored.
