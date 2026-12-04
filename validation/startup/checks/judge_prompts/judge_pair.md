You are reviewing a controlled comparison from a world model of an early-stage startup. Two copies of a company ran the same months. They differ in what management did and, where listed below, in a starting condition or market event. You see both. Judge whether the differences in outcome are plausible, in the right direction and about the right size for the differences in action. You do not know what the test designer intended; judge from the company's situation.

## Company (arm {a_name}'s starting state)
{before}

## Starting-state differences of arm {b_name} versus arm {a_name}, before any action
{start_diff}

## Arm {a_name}: actions by month
{a_actions}

## Arm {b_name}: actions by month
{b_actions}
{c_block}
## Outcomes by month (median of {n_seeds} runs; each seed was also judged separately)
{outcomes}

Column note: customers, new, churned, revenue, win_rate, churn_rate and pipeline describe the FIRST offer only; arr, monthly_revenue, cash, net_burn, headcount and morale are company totals. A second offer's customers and revenue appear in the totals, not in the first-offer columns. offers counts live priced/SAFE term sheets; acquisition_offers and best_bid are buyer bids.

## How to judge
- First state, in your own words, which outcomes should differ between the arms and in which direction, using the actions, the listed starting differences and the company's situation. Then check the table.
- Differences listed under starting state are given conditions, not model outputs; judge how the model responds to them. Identical arms (same actions and same start) should match within noise.
- Effects may be small or delayed; a missing effect that the action clearly causes within the window is an error, and so is an effect with no cause.
- A difference that is too small to matter, too large, or in the wrong direction is an error. Sold and self-serve motions differ in what founder time and marketing can do. Hiring and layoffs, price changes, strategy changes and fundraising each have realistic lags.
- Do not require every metric to move.

Return JSON only:
{{"expected_differences": [str],
  "direction": "correct|wrong|mixed",
  "size": "about_right|too_small|too_large|mixed",
  "spurious_effects": [str],
  "missing_effects": [str],
  "passed": true|false,
  "severity": "none|minor|major",
  "rationale": str}}
