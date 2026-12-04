You are reviewing one simulated month from a world model of an early-stage startup. A management team set intent (plan, budgets, offers, asks); the world model decided what happened. Judge only whether the month's changes are plausible given the starting state and what management did. You are not judging whether management chose well.

## Company at the start of the month
{before}

## What management did this month
{action}

## Company at the end of the month
{after}

## Largest changes (computed from the two snapshots)
{changes}

## How to judge
- Customers, revenue, hires, offers from investors and valuations are outcomes. Management cannot set them directly; they follow from the state and the actions with realistic delay and noise.
- Reasonable monthly scale for a company like this, as priors not targets: self-serve consumer or prosumer products can move customers by several percent a month; sold mid-market or enterprise motions move slowly and lumpily, and one named enterprise contract usually takes several months; hires arrive over months, not instantly, and below-market pay slows and weakens hiring; layoffs take effect at month end with a severance month of cost; a fundraise takes months of founder time and does not guarantee offers; a pivot costs momentum.
- Revenue and cash must reconcile: cash falls by about net burn; revenue equals customers times price within a stated pricing structure; headcount changes must match what was opened or cut.
- Do not reward or punish a change merely for being large or small. Ask whether this company, this month, with this action, would plausibly do that. If a plausible range is wide, rate neutral.
- A change in the wrong direction (for example churn falling after a large price increase with no other cause) or an effect with no cause (a jump in customers when nothing changed) is an error. A missing effect that the action clearly causes is an error too.

Return JSON only:
{{"coherent": true|false,
  "rated": [{{"field": str, "direction": "correct|wrong|neutral", "magnitude": "too_big|about_right|too_small|na", "note": str}}],
  "issues": [str],
  "severity": "none|minor|major"}}
Rate the 8 most informative changes. Use short notes. "coherent" is false only if some change is clearly implausible or internally inconsistent.
