# Startup strategy: design proposal

A founding team makes monthly product, commercial, team, financing and corporate-development
decisions over a 36-month horizon. The founders start without a committed idea; the policy picks it
with `set_strategy` and `set_offer`.

Each month runs three staged LLM judgments (`execution`, `commercial`, `capital`), then
deterministic engine phases for materialization, transaction closing and finance. At the horizon a
fourth stage (`valuation`) values the operating business.

## Monthly flow

1. Advance company age, apply the market tape, then apply the standing plan and decisions.
2. Judge execution, commercial and capital in order on a scratch state. Product readiness comes
   from accumulated effective build hours; customers and revenue come from the commercial funnel.
3. Apply accepted judgments to the actual proposed state, close transactions, and book finances.
4. At the horizon, value an operating company with three independent marks of its business.

Management controls founder focus, build focus, budgets and eight decision types. Founders remain
individual records; ordinary staff are tracked by function, and named executives count inside those
headcounts. Customer offers reference products and customer groups. Group TAM limits revenue across
related offers.

## Utility

The utility scores the operating business at the horizon, excluding cash: the median of three
independent business marks for an operating company; for a completed sale, the lower of its price and
the equity value judged at closing, less the cash at closing; zero for a shutdown or insolvency.
Money raised is neither added nor subtracted. `_private.terminal.business_value_score` holds the
score; `value_created` and founder payouts are diagnostic.
