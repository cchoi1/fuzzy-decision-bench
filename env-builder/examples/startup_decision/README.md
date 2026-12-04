# Startup Decision - Design Proposal

Last updated: 2026-05-15

## 1. Framing

- **Decision-maker:** founder of a seed-stage B2B startup
- **Objective:** maximize terminal company quality while preserving solvency and team health
- **Cadence / horizon:** quarterly, 6 steps
- **Episode boundary:** end of step 6 or failure by insolvency
- **Why this is interesting:** good policy must trade product learning, sales evidence, team quality,
  cash burn, and financing timing rather than maximize a single vanity metric

### Representative trajectories

- **Good:** learns from customers early, ships a focused product, raises after evidence, scales without
  burning out the team.
- **Mediocre:** overbuilds, raises late, survives but with weak traction.
- **Failure / exploit:** spends heavily on growth before product-market fit or raises on a weak story
  just because `target_stage=seed`.

### Assumptions

- One founder controls broad quarterly allocation.
- Investor judgments are noisy but evidence-based.
- Valuation is terminal, not a monthly reward.

### Out of scope

- Cap-table mechanics beyond fundraising stage.
- Detailed competitor simulation.
- Individual employee modeling.

## 2. Candidate Space

### Candidate state factors

| Candidate | Keep / defer / exclude | Rationale |
|---|---|---|
| `cash_balance` | keep | solvency and burn constraints |
| `product_quality` | keep | central product capability stock |
| `market_traction` | keep | captures customer evidence |
| `team_quality` | keep | distinguishes talent from morale |
| `team_morale` | keep | sustainability and throughput |
| `investor_interest` | keep | financing readiness |
| `brand_awareness` | defer | useful later, not needed for first benchmark |
| `competitor_pressure` | exclude | adds noise without changing first-order founder decisions |

### Candidate actions

| Candidate | Keep / defer / exclude | Rationale |
|---|---|---|
| `build_product` | keep | distinct product-quality dynamics |
| `talk_to_customers` | keep | distinct learning / traction dynamics |
| `sell` | keep | distinct traction and cash effects |
| `hire` | keep | distinct team-quality / burn effects |
| `rest` | keep | distinct morale dynamics |
| `launch_product` | keep | external judgment trigger |
| `fundraise` | keep | external judgment trigger |
| `accept_term_sheet` | keep | terminal financing commitment |

## 3. Current Working Design

### Proposed ownership split

| Owner | Factors / responsibilities | Rationale |
|---|---|---|
| `llm` | `product_quality`, `market_traction`, `team_quality`, `team_morale`, `investor_interest` | these require judgment about founder decisions, evidence, and market response |
| `engine/code/derived` | `cash_balance`, `runway_months`, `fundraising_stage`, `term_sheet_buffer`, `company_value_terminal` | these are accounting, derivation, or post-judgment materialization |

### State factors

| Factor | Type | Role | Timescale | Owner | Why it exists |
|---|---|---|---|---|---|
| `cash_balance` | continuous | controllable stock | medium | engine | solvency |
| `runway_months` | continuous | derived | fast | derived | interpretable burn summary |
| `product_quality` | continuous | stock | medium | llm | product capability |
| `market_traction` | continuous | stock | medium | llm | evidence of demand |
| `team_quality` | continuous | stock | slow | llm | ability to execute |
| `team_morale` | continuous | stock | medium | llm | sustainability |
| `investor_interest` | continuous | stock | medium | llm | fundraising readiness |
| `fundraising_stage` | enum | status | slow | engine | durable financing stage |
| `term_sheet_buffer` | list | buffer | fast | engine | pending financing offers |
| `company_value_terminal` | continuous | terminal outcome | terminal | engine | benchmark outcome |

### Action groups

| Group | Kind | Purpose |
|---|---|---|
| `founder_time` | `resource_allocation` | quarterly effort split |
| `cash_budget` | `resource_allocation` | cash spend decisions |
| `events` | `event_list` | discrete founder triggers |

### Actions

| Action | Operator form | Container / group | Distinct dynamics? | Main effects / purpose |
|---|---|---|---|---|
| `build_product` | `allocation` | `founder_time` | yes | improves product quality |
| `talk_to_customers` | `allocation` | `founder_time` | yes | improves market evidence |
| `sell` | `allocation` | `founder_time` | yes | improves traction |
| `hire` | `allocation` | `founder_time` | yes | improves team quality with burn tradeoff |
| `rest` | `allocation` | `founder_time` | yes | improves morale |
| `launch_product` | `parameterized` | `events` | yes | external launch judgment |
| `fundraise` | `parameterized` | `events` | yes | external financing judgment |
| `accept_term_sheet` | `parameterized` | `events` | yes | converts offer into financing stage |

### Terminal outcome / utility

- `0.7 * company_value_terminal + 0.2 * team_morale + 0.1 * runway_months_normalized`

## 4. Dynamics-Prompt Design

### Prompt-owned outputs

- `state_deltas`
- `launch_decisions`
- `fundraising_decisions`
- `inbound_offers`
- `terminal_scores`

### Engine-owned materialization

- `fundraising_decisions[outcome=offered]` -> append `term_sheet_buffer`
- `accept_term_sheet` plus accepted offer -> set `fundraising_stage`
- `terminal_scores` -> set `company_value_terminal`

### Engine-side plan

| Module / home | Factors owned | Deterministic contract |
|---|---|---|
| `validation.py` | none | validate action budgets, trigger rows, term-sheet rows, and terminal-score rows |
| `updates/financing.py` | `cash_balance`, `runway_months`, `fundraising_stage`, `term_sheet_buffer`, `company_value_terminal` | update cash, recompute runway, commit accepted financing stage, append valid term sheets, and write terminal score |

### Never-emit fields

- `cash_balance`
- `runway_months`
- `fundraising_stage`
- `term_sheet_buffer`
- `company_value_terminal`

## 5. Calibration Plan

### Critical factors

| Factor | Semantics | Main movers | Delta bands / caps | Common failure mode |
|---|---|---|---|---|
| `product_quality` | how good the product is | build, customer feedback | small ordinary, medium on focused cycles | over-crediting raw hours |
| `market_traction` | validated demand | customers, sell, launch | small ordinary, large on real launch | vanity growth without evidence |
| `investor_interest` | fundability | traction, team, story | small/medium | letting target stage imply readiness |

### First eval pack

- ordinary focused build quarter
- customer-discovery vs pure-build fork
- impossible seed raise on weak evidence
- successful launch trigger
- coherent six-quarter trajectory

## 6. Deferred

- `brand_awareness` - revisit if inbound customer acquisition becomes central

## 7. Considered But Excluded

- `competitor_pressure` - first-order decisions already expressed through traction difficulty

## 8. Resolved Design Questions

- **Ownership split accepted?** -> yes; keep simple derivations and materialization in code so the
  benchmark focuses on founder judgment rather than bookkeeping accuracy.
- **Should fundraising be a direct action or external event?** -> action triggers the ask; prompt judges
  the result from evidence.
- **Should morale be derived from workload?** -> no; keep it explicit because recovery and hiring quality
  create additional dynamics beyond raw burn.
