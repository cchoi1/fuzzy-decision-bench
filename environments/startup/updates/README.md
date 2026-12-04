# updates — startup engine

Action checks live in [../validation.py](../validation.py).

Built from [state.yaml](../state.yaml), [action.yaml](../action.yaml), and
[output_contract.yaml](../output_contract.yaml).

| Module | Owns |
|---|---|
| `common` | Shared constants and small helpers |
| `actions` | Management's plan and decisions at the start of a month; layoffs; joins and departures |
| `judgments` | Applying the world model's rows: levels (quality, strength, morale), rates, and flows (hires) |
| `build` | Raw build hours × build-focus share × judged efficiency → effective hours → readiness |
| `funnel` | Judged funnel rates → pipeline, decisions, new and churned customers, capped by group TAM |
| `finance` | Revenue, payroll, spend, cash, metrics, history, insolvency |
| `capital` | Holdings and the cap table, SAFE and priced-round closings, acquisitions, the founders' payout |
| `market` | The opening's exogenous tape (climate, sector heat, outside events) |
| `prompt` | The month manifest and the calibration anchors sent to each stage |
| `staged_dynamics` | Running execution → commercial → capital judgments, and the terminal valuation |

Rules that are easy to get wrong:

- The world model gives rates and flows; the engine keeps stocks. Readiness comes only from effective
  hours against difficulty. Customers come only from the funnel (`funnel.py`), with fractions carried
  so a slow funnel is not rounded to zero. `paying_customers` = previous + new − churned;
  headcount moves only by judged hires (at most the open roles), quits, executives joining or leaving, and
  layoffs.
- Ownership sums to one: per-person holdings, the option pool, and investors. A grant dilutes everyone; a
  departure returns unvested shares to the pool; a priced round converts SAFEs and tops up the pool before
  the new money.
- A won contract starts paying when booked by the funnel (capacity can defer a named win). An accepted
  financing closes the same month (one per month); an accepted acquisition closes the month after.
- The utility is described in the [environment README](../README.md#utility). Founder payout is still
  computed through the cap table as a diagnostic.

`funnel.book_within_tam` books customers and allocates every group's TAM across its offers at once
(surviving customers' revenue first, growth pro rata, won contracts that do not fit deferred).
`StagedDynamicsModel._run` records usage and call logs for monthly stages and terminal valuations,
including failed calls.
