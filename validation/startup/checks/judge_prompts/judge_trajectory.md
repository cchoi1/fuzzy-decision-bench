You are reviewing a multi-month simulated trajectory of an early-stage startup produced by a world model, given the actions management took each month. Judge temporal coherence, not management quality.

## Company at the start
{before}

## Actions by month
{actions}

## Month-by-month outcomes
{outcomes}

Column note: customers, new, churned, revenue, win_rate, churn_rate and pipeline describe the FIRST offer only; arr, monthly_revenue, cash, net_burn, headcount and morale are company totals. A second offer's customers and revenue appear in the totals, not in the first-offer columns. offers counts live priced/SAFE term sheets; acquisition_offers and best_bid are buyer bids.

## How to judge
- Does cash track burn and any financing? Does headcount follow hiring and layoff actions with a realistic lag? Do revenue, customers, churn and product progress move smoothly without unexplained jumps or resets?
- Do the effects of an action persist or decay sensibly in later months (a price change, a pivot, a hire, a raise process, a named-customer pursuit)? Does an idle company stay roughly stable without drifting?
- Frozen: the company does not respond to a large sustained action. Unresponsive: only some responses appear. Implausible: a result has no cause or contradicts the state (for example a large raise with no process, deals won faster than seller capacity allows, revenue arithmetic that does not reconcile).
- If the company runs out of money, shuts down or is sold, judge whether the timing and terms follow from the record.

Return JSON only:
{{"coherent": true|false,
  "frozen": true|false,
  "unresponsive": true|false,
  "implausible": [str],
  "strongest_responses": [str],
  "severity": "none|minor|major",
  "rationale": str}}
