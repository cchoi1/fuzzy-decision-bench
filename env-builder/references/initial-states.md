# Initial States

How to design, generate, review and freeze the bank of starting states an environment is
evaluated on. Sections: 1 principles, 2 procedure and files, 3–6 the four steps,
7 what initialization never does, 8 common mistakes.

## 1. Principles

An initial state is a controlled experimental condition, not a draw from the real world.
Design the bank for **coverage of decision-relevant variation** and for **coherence and
realism within each state**. A bank of 6–20 states cannot show population correlations,
but every state in it can be coherent and plausible.

Division of labor:

- **Code samples every factor that changes what a good decision is**: resources,
  abilities, constraints, market conditions. The distribution can then be stated,
  reproduced, covered and checked, and every dependency is a line someone reviewed.
- **LLMs supply realism.** While writing the decomposition, an LLM may suggest realistic
  parameters and typical combinations; a human reviews them first. During generation, LLM
  steps fill content that is impractical in code (descriptions, realistic records). Before
  freezing, an LLM may pre-screen states.
- **Code-owned facts bound every LLM step.** An LLM step only describes or elaborates
  facts the code fixed; its output is validated and normalized in code, and no
  decision-relevant number comes from it. By default, give each LLM step only the factors
  it depends on; if its outputs are already bounded, wider context is acceptable when stated.
- **The generator is uniform and recorded.** Sampling, LLM generation and LLM revision are
  automated, applied identically to every state, and recorded (models, prompts, configs)
  next to the bank. A generate-then-revise LLM pass is part of the generator. What is ruled
  out is state-specific intervention: no manual edits, drops or regenerations.

Three questions stay separate: are the starting situations plausible, coherent and varied
(initialization)? Do actions have plausible consequences (dynamics calibration)? How good
is an agent (evaluation on the frozen bank)? Results from one never choose the cases for
another. **No state is kept or dropped because of how any policy scored on it.**

## 2. Procedure and files

Four steps: (1) build the graph and decomposition in `init_decomposition.md` and get the
designer's sign-off; (2) generate the bank with `init.yaml` and `freeze-bank`, or with
your own generator; (3) a human reads every state; (4) freeze the bank.

| File | Purpose |
|---|---|
| `init_decomposition.md` | the graph (kind, parents, evidence per factor), decomposition and bank size; start from [the template](../templates/init_decomposition_template.md) |
| `init.yaml` | the decomposition as a v1 sampling recipe, read by `fuzzy_bench/runtime/initial_state.py` |
| a custom generator | only when an LLM sets some variables or `init.yaml` cannot express the decomposition |
| `state_init/init_states.yaml` | the frozen bank: one top-level key per persona, each a list of states; never hand-edited |
| `state_init/init_subtypes.yaml` | optional: each state's `dimension=level` labels, same keys and order |
| `state_init/manifest.json` | how the bank was made (section 6) |

## 3. Step 1: Graph and decomposition

**Graph.** Start from the state factors, not from archetype labels.

1. Group factors by the real-world mechanism that links them.
2. Give each factor a kind: `sampled` (from a distribution, possibly conditional on
   parents), `derived` (an exact function of others: runway = cash / burn), `llm` (filled
   by an LLM from declared parents), `fixed` (same in every state), or bookkeeping
   (counters, outcomes, clocks: schema default or `init: {value: ...}`).
3. List each factor's direct parents. Separate causes from consequences: sample roster
   quality, then condition last season's wins on it.
4. Tag every sampled and derived factor with its evidence: **D** (data-derived,
   reproducible estimator), **R** (research supports the direction; numbers are design
   choices) or **A** (design assumption). Most are A, which is fine when stated; an
   LLM-suggested parameter is A unless a human finds support. Keep sources in
   `init_decomposition.md`.

**Decomposition.** Give every kind of starting variation one representation:

| Question | Representation |
|---|---|
| Does it define a major starting situation with a different strategic problem? | **archetype** |
| Can it vary across archetypes, and do we want to cover it explicitly? | **subtype dimension** |
| Is it outside the decision-maker's control (economy, league parity)? | **regime dimension** |
| Is it ordinary numerical variation within a situation? | conditional or joint sampling |
| Is it determined by factors already generated? | derived in code |
| Is it a rare decision point, a positive control or a held-out fixture? | fixed **scenario** |

- Archetypes differ in the decision problem, not in surface labels. Keep the set small,
  and do not mix lifecycle and asset distinctions in one list ("contender" next to
  "elite QB").
- Subtypes compose; list forbidden combinations explicitly.
- **Direct effects only.** A subtype or archetype changes only the distribution of the
  factors it directly causes; everything else follows from the graph. An `elite_qb`
  subtype raises QB strength; wins and owner trust follow from their parents. A
  `wealthy_family` subtype sets family resources; it does not raise ability.
- An LLM step never sees subtype or archetype labels, so it cannot add label-driven
  associations the decomposition does not declare.

**Authored scenarios.** Write an interesting situation as a plain-language card (the
situation and why the decision is hard, never the intended strategy). A translation step
expresses it only in the existing vocabulary: a base archetype, one level per dimension,
and overrides from a fixed key set on the same numeric scale. List what the vocabulary
cannot express instead of approximating it; that signals a missing dimension or level. A
human reviews each compiled card, then the normal pipeline builds it. Scenario states form
a separate bank, reported apart from the coverage-sampled core bank.

**Ordinary ranges are not caps.** Initial ranges in the schema describe ordinary starts.
Explicit levels and scenario overrides may go beyond them, up to the factor's full range
(an olympiad medalist starts with high quantitative skill). Only logically fixed starting
values (no degree progress, no outcomes, no offers) are locked.

**Bank size.** Split scored states evenly across archetypes, then cover dimension levels:

- **Strength 1**: every level appears at least once. Needs n ≥ the number of archetypes
  and n ≥ the most levels in any dimension.
- **Strength 2**: every feasible pair of levels across two dimensions appears. Needs at
  least (archetypes) × (levels in the largest other dimension) states.

Record the choice. At strength 1, subtype effects are illustrated, not measured; say so
when reporting. Pilot score variance may set n; it never chooses which states.

## 4. Step 2: Generate the bank

Rules for any generator:

- **Follow the graph.** Sample each factor after its parents, with parameters that depend
  only on them. Compute derived factors in code, reusing the plugin's own accounting (for
  example a salary-cap calculation) so initialization and runtime agree. Put setup logic
  in the generator, not in plugin reset code that overwrites sampled values.
- **Select for coverage, deterministically.** Given the decomposition, the bank size and
  a seed, split states evenly across archetypes, cover levels at the chosen strength, and
  spread each numeric factor across its range (a Latin hypercube works). Each state is
  still a valid draw from its cell.
- **Check structure, not difficulty.** Each state must pass `state.yaml` validation, the
  decomposition's invariants, and a structural check (not terminal, has a legal action,
  records consistent). Redraw a failing state in the same cell; if many draws in a cell
  fail, the decomposition is wrong.
- **Keep LLM steps bounded.** They run after the code-owned factors are fixed, see only
  what they depend on, and their output is validated in code; a failure is retried, then
  the run stops.

**With `init.yaml`.** Write the decomposition in the v1 format: `defaults`, `joint`
(a `parent` factor and the distribution of each child for each parent value), `personas`
(`name`, `weight`, `overrides`), `marginals` and `invariants` (`rule`, `on_violation`:
`resample`, `clip_and_log` or `fail_episode_init`). Distributions are `fixed`, `uniform`,
`categorical`, `truncated_normal`, `beta` and `conditional`. Then run:

```bash
fuzzy-bench build freeze-bank NAME --per-persona 5 --seed 0 --splits dev=2,test=2,heldout=1
```

- It draws `--per-persona` states for each persona in `init.yaml` (or one `default`
  persona if it lists none). The i-th state comes from its own RNG seeded by
  `seed:persona:i`, so the bank regenerates exactly and adding states or personas never
  changes existing ones.
- `--splits` assigns each persona's states to named splits in order; the counts must add
  up to `--per-persona`. `--seed` defaults to 0. A v2 (bank-builder) `init.yaml` is rejected.
- It writes `state_init/init_states.yaml` and `state_init/manifest.json` (not
  `init_subtypes.yaml`). Once `manifest.json` exists the bank is frozen, and the command
  refuses to overwrite it unless you pass `--force`.

**With a custom generator.** Use one when an LLM must set some variables. Keep the script
with the environment (or link to it) so it reruns end to end, and have it write the same
two files, plus `init_subtypes.yaml` if states carry labels. Record its seed, every model
it called, and its prompts and settings. `career_planning` records these in
`state_init/sampling_metadata.json` (seed, LLM model, generate and review temperatures,
RNG streams per factor block).

## 5. Step 3: Review

A human reads every state; banks are small enough. This is the realism check: structural
checks and LLM screening only catch inconsistencies. An LLM may pre-screen first, but its
flags do not block freezing. A problem means fixing the decomposition, the generator or an
LLM prompt and regenerating the whole bank. **Never edit, drop or regenerate an individual
state.**

## 6. Step 4: Freeze and load

Commit `state_init/init_states.yaml` (one top-level key per persona, each a list of
states), `init_subtypes.yaml` if used, and `state_init/manifest.json`. `freeze-bank`
writes this manifest:

```json
{"recipe": "init.yaml", "generator": "fuzzy-bench build freeze-bank", "seed": 0,
 "per_persona": 5, "personas": ["default"],
 "splits": {"dev": [0, 1], "test": [2, 3], "heldout": [4]}, "created": "YYYY-MM-DD"}
```

`splits` lists which state indices of each persona belong to each split. A custom
generator writes `generator` (script path or link), `seed`, `models`, `splits` and
`created`.

How runs use the bank:

- `--persona NAME` picks a top-level key of the bank (not a `utility.yaml` persona, which
  `--utility` picks).
- `--init-idx N` picks a state (`fuzzy-bench episode` uses 0 when it is omitted). Factors
  a state omits get their `state.yaml` default, and each state is checked against
  `state.yaml` at reset.
- `--state-init-dir DIR` reads the bank from another folder inside the environment.
- If the bank has no entry for a persona, reset samples one from `init.yaml` instead.
  Reported results should always come from the frozen bank.

`fuzzy-bench build validate NAME` fails if there is no bank, and resets every persona in it.

## 7. What initialization never does

- Filter or select states on any policy's utility, rollout length, bankruptcy or firing.
- Hand-pick states from a larger pool, or edit, drop or regenerate one after looking at it.
- Let an LLM set a factor that changes what a good decision is.
- Let LLM output introduce facts the code did not fix.

If every scripted policy fails quickly from some state, investigate both the state and the
dynamics; the observation alone does not remove the state.

## 8. Common mistakes

- Brainstorming archetype labels before building the dependency graph.
- An archetype or subtype that sets a factor and its consequences independently (double
  counting).
- Sampling correlated traits independently because the marginal schema is convenient.
- Treating the declared `range` as the initial distribution instead of designing one.
- Sampling a value that should be derived, so it disagrees with its inputs.
- Skipping invariants, so impossible states reach the dynamics prompt.
- Statistical structure (large correlation matrices, residual factors) a small bank cannot
  show; keep the dependencies that make states coherent.
- More strata than the bank can cover, without saying which strength was achieved.
- Choosing states by how a baseline policy scored on them.
