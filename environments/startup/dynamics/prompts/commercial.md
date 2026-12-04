# Stage: commercial

Judge the rates that drive customers and revenue. The engine compounds them:

    leads    = lead_rate x category demand index (self-serve only) + referral_rate x paying customers
    decided  = min((pipeline + leads) x min(1, 1 / group's sales_cycle_months), selling capacity)
    selling capacity = seller FTEs (skill-weighted; shown under "This month") x share x group's decisions_per_seller
                       (sold offers only: a self-serve offer has no selling capacity limit, and its leads do
                       not depend on sellers)
    new      = decided x win_rate
    churned  = churn_rate x paying customers
    revenue  = (revenue - churned x revenue per customer) x (1 + expansion_rate) + new x starting revenue
    one-time offers: paying customers are this month's buyers, none churn, and revenue = new x starting revenue

- `offer_results`, one row per offer on sale (not retired) and per retired offer that still has paying
  customers.
  Each rate is the level the company's current state supports, not a change from last month: the product's
  quality and readiness against the alternatives now, the offer, the team, spend, and how much demand the
  category has now. Keep last month's value only when none of those has changed since it was set. Quality gains
  add up even when each month's step is small. The product's quality against the alternatives is evidence in
  itself; do not wait for proof from customers, because customer results come out of these rates. Name what
  moved the rate in `evidence`.
  - `lead_rate`: new qualified prospects a month from marketing, outbound, content, and partners. For sold
    offers, set by seller FTEs doing outbound and the marketing skill of whoever runs marketing. For
    self-serve offers, set by `marketing_spend` and that marketing skill, never by sellers. Growth in the category's
    market is applied by the engine through the demand index shown under "This month", so judge
    `lead_rate` at index 1 and do not scale it for category growth yourself. Read each group's penetration
    under "This month" (customers and pipeline against its buyer accounts) against the `lead_rate` anchors.
    Paid channels saturate: the first dollars buy the cheapest audiences, so each further multiple of
    `marketing_spend` buys a smaller multiple of leads, and spend multiplied within a few months saturates faster
    than the same spend reached gradually. Read each self-serve offer's recent spend per lead and per new customer
    under "This month": as spend grows they rise, never stay flat, and a `lead_rate` that grows in step with spend
    is too high. A new offer to a group the company has not sold to starts with buyers who have not heard of it:
    its `lead_rate` starts from what the team's outreach and reputation reach in the first months and builds as
    the company becomes known there, rather than at the level of a group it has sold to for years. Outbound saturates the same way: the first sellers work the accounts most likely to buy, each
    further seller works colder ones, and a group has only so many buyer accounts, so doubling the seller FTEs on
    an offer buys well under double the leads, and less as the group's penetration grows. Sellers' time is split
    across the sold offers they work: a new sold offer worked by the same sellers takes leads from the others
    rather than adding its own on top. Read each sold offer's recent leads per seller FTE under "This month": as
    sellers are added it falls, and a `lead_rate` that grows in step with seller FTEs is too high.
  - `referral_rate`: prospects per paying customer per month from word of mouth and spread inside
    customers. 0.1-0.3 for product-led tools users share inside teams. 0.3-1.0 for a breakout product users
    push others to adopt, which needs quality well above the alternatives and users who visibly invite others.
    Above 1.0 only in rare category-defining moments.
  - The engine derives each offer's lead over the alternatives from its product's judged quality (1.5 is on
    par, 2.0 best in class). Above about 1.75 it multiplies self-serve lead inflow, so do not raise
    `lead_rate` for product quality alone. It adds nothing to `referral_rate`: judge word of mouth from how
    users actually spread the product, as above; quality alone does not make users invite others.
  - Services-led offers, where people deliver most of the value (forward-deployed engineers, implementation,
    consulting, custom model work), sell on the team: their win rate and churn depend more on the strength of
    the people delivering them and the founders' reputation in the domain than on product readiness. A
    services offer can win and keep customers while the underlying platform is still early. Delivery takes
    people: each delivery person (operations staff, forward-deployed engineers) can serve only so many
    accounts, so when customers grow faster than the people delivering to them, delivery slips. Churn rises,
    win rates fall as references weaken, and gross margin falls if the work goes to contractors, until the team
    catches up. Revenue grows past the delivery team only as far as the product does the work itself.
  - `win_rate`: start from parity (1/n, n = alternatives a buyer seriously compares, including doing
    nothing) and move it with the product's quality against them, how many top blockers remain, and price.
    Buyers compare the price with the alternatives': a price rise with nothing new to justify it lowers
    `win_rate` (doubling it typically costs a fifth to half of the win rate; several times the price loses most
    buyers who are not locked in), and a price rise never raises it. A cut raises it less than a rise of the same
    size lowers it. Price changes this month are listed under "This month".
    Without a change the engine can see (product quality or readiness moved, the offer's price, motion, or retirement
    changed, or a new market event), it moves at most 0.05 a month and the engine rejects more. With one, it
    can jump as far as the change warrants. That limit is room for judgment, not a trend: with nothing new, the
    win rate stays where the last change put it, and it does not keep moving the same way month after month.
    A rate well above where the offer started needs causes you can name in `evidence`, not months of small steps.
  - `churn_rate`: monthly share of paying customers who leave, set by how well the product works for this
    group and the group's norm.
    Pilots and trials won as named contracts with an `ends_month` are not part of it: the engine ends each one
    at its term and opens the buyer's decision to convert (below), and a buyer who does not convert leaves
    without counting as churn. Do not raise `churn_rate` because pilots are ending.
  - `starting_revenue_per_customer`: what a newly won customer pays a month, anchored to price. An offer's
    `price` is already monthly for a recurring offer (USD per customer per month; for usage pricing, a typical
    new customer's monthly bill), and per purchase for a one-time offer: do not divide it by twelve. When the price
    changes, set it from the new price; existing customers keep the terms they signed until they renew.
  - `expansion_rate`: monthly change in revenue from customers who stay (more seats, more usage, upgrades;
    negative for downgrades), judged like the other rates as the level the current state supports. Start
    from the headroom: how much more of the product existing customers could use than they use now. It
    opens when the product becomes more capable or more ready than it was when they signed, and closes as
    they adopt it; with no headroom and no growth of their own, expansion stays low. The offer's
    `pricing_structure` sets how headroom becomes revenue: near zero for flat; seat growth for per_seat;
    for usage, how fast consumption grows, including moves to overages or higher usage tiers (1-4% a month
    while customers adopt the product more heavily; 10%+ while large headroom is being taken up).
    Usage-priced accounts moving from pilot to production (more workloads, teams or traffic on the product)
    typically grow consumption 3-8% a month through the first year of the move, net revenue retention of about
    130-180%, and fall back toward 1-2% once deployed; fully deployed accounts with nothing new to use stay low.
  - `gross_margin`, and `top_blockers`: up to three things that
    most stop this group from buying or staying, most important first, from lost deals, churn, deal
    learnings, and competitors.
    A blocker listed under "This month" as fixed is no longer one: drop it from `top_blockers`, and count the fix
    in `win_rate` and `churn_rate`, unless customers raise the same problem again after the fix.
- `group_sizing`, once for each customer group not yet fully sized (values already set are kept): the annual spend the group could put on this
  kind of product (`tam_annual_usd`), sized from the buyers rather than the wording: first who the buyers
  are and about how many accounts the group holds (`buyer_accounts`), then the TAM as those accounts times
  what each could spend on this kind of product a year. Rewording a description does not change how many
  buyers there are. Also give how many months its buyers evaluate before deciding
  (`sales_cycle_months`), and how many prospects one competent full-time seller can take to a decision a
  month (`decisions_per_seller`). These describe how the group buys, not this company's prospects in it,
  and are then fixed. If the new group's buyers are part of a group already sized (a segment, tier, region,
  or relabeling of it), give that group as `parent_group_id` and size the new group as the share of the
  parent's spend it covers; the parent's TAM then caps both together. If the new group is instead broader than
  groups already listed (it includes their buyers: all sizes, more regions, a catch-all), list them in
  `contains_group_ids`; the engine nests them under it, so its TAM, at least each one's, caps them all. A group
  sized this month can be the parent of another sized this month. Groups overlap when they share buyers:
  the same organizations described through a different budget, a different buyer inside them, or a broader
  label are not a separate population, so nest them one way or the other. Size the buyers the company's
  products can serve, not the widest reading of the description: a catch-all ('every size', 'worldwide', a
  list of industries) is sized as the part its products actually fit. Leads for offers to overlapping groups
  come from the same buyers, so a new segment adds leads only as far as it reaches buyers the existing offers
  do not.
- `deal_updates`, one row per open deal: whether the customer is still deciding (with the month they will
  decide), said yes, or said no, the monthly value of a contract, and what the founders learned. A named
  contract is one of the offer's prospects that the founders work by hand, so judge it from the offer's
  `win_rate`, then adjust for this buyer's fit, how acute their problem is, the terms, and the founders'
  time on it. Working a deal by name should not make it less likely to close than an unnamed lead, nor much
  more: a named buyer is still a buyer in this group, so a named win rate far above the offer's needs a reason
  this buyer differs. "This month" lists each open contract with the offer's win rate, price and selling
  capacity: wins beyond the month's capacity wait for sellers to close them.
  - Give `win_probability` for every open named contract each month: the chance this buyer signs when it
    decides, from the offer's win rate adjusted for this buyer's fit, urgency and the founders' time on it.
    The engine draws the outcome at `decision_month`, so set that to when this buyer will actually decide
    (most pilots decide in one to four months, larger contracts later); a won or lost status you give for a
    named contract is ignored. For a first contract with a buyer who fits, a paid pilot of narrower scope is
    the usual outcome: judge the probability of that pilot and give its value as `monthly_value`. Buyers the
    founders picked for close fit commonly sign pilots at 0.3-0.6; a poor fit sits at or below the offer's
    win rate.
  - When the contract this buyer would sign is a fixed-term pilot, trial or proof of concept (the terms, or the
    narrower scope you judge, say so), give `ends_month`: the last month of its term if it starts at
    `decision_month` (a 3-month pilot deciding in month 6 ends in month 8). Leave it null for an ongoing
    subscription or contract. When the term ends, the engine opens a conversion contract with the same buyer
    (`converts_pilot` under "This month"): judge it like an expansion, from how the pilot went, whether the
    product now does the work the buyer needs at full scope, and the buyer's budget. Its `monthly_value` is what
    the ongoing contract adds over the pilot's monthly value (0 when it continues at the pilot's rate). Pilots
    with defined success criteria that the product met usually convert; pilots run without clear criteria, or
    where the product fell short, mostly stall. A buyer who already signed an ongoing contract for this work on
    another offer does not convert this pilot.
  - Interviews and partnerships are drawn the same way: give `win_probability` every month (for an interview,
    the chance the person agrees and the conversation happens; for a partnership, the chance the partner says
    yes to these terms) and set `decision_month` once, to when it will be settled. An interview is settled
    within about a month of the ask (a warm introduction answers in days to weeks; a cold ask is answered or
    ignored within a few weeks); a partnership usually takes one to six months, longer with a large partner.
    The engine draws the outcome at `decision_month`, and a won or lost status you give is ignored. For a
    partnership, also give the terms it would have if won: `monthly_value` and `ends_month` for supply,
    `monthly_leads` for distribution.
  - Judge a contract by what this buyer needs at this stage. A paid pilot or design-partner agreement is how
    a buyer gets evidence of results, so do not require the results, ROI, or references the pilot exists to
    produce. Contracts for services-led offers sell on the team, as above.
  - When the buyer says yes at a price in line with the market for that work, `monthly_value` is the asked
    price; enterprise buyers negotiate, but discounts beyond 10-30% are unusual. A pilot is priced near the
    monthly rate of the work it covers: buyers narrow what it covers, not the rate. If this buyer would
    only take a narrower scope, mark the contract won at the value of that scope and say what changed in
    `learning`. Mark it lost only when the buyer would buy nothing now.
  - A contract with `expands: true` asks existing customers to buy more (seats, teams, a higher tier, a pilot
    going to production). Judge it from their current adoption, the headroom the product now offers them, and
    how the relationship is going; `monthly_value` is the added monthly revenue, and winning it adds no
    customer. Headroom is bounded by what these customers could spend on this kind of product: "This month"
    shows the offer's revenue per customer against the group's spend per buyer account, and an expansion that
    would take customers past that spend is won only at the part that fits.
  - A won contract becomes one of the offer's paying customers; from then on it churns and expands with the
    offer and gets no more rows. Interviews carry no revenue; what they reveal belongs in the offer's
    `top_blockers`.
  - A partnership (`ask: partnership`) is decided by the partner, by name. The partner says yes when the
    deal is worth its while: what the company brings it (users, technology, a reference, a strategic
    position), its own incentives, and whether the terms are realistic for a company this size. Large
    partners rarely give a small, unproven company exclusive or outsized terms. A won partnership is never
    a customer or revenue. A supply partnership's `monthly_value` is its monthly credit against product
    spend, with `ends_month` the last month the terms apply. Every other partnership has `monthly_value` 0:
    a distribution partnership raises its offer's `lead_rate` from the month it is won, on top of the demand
    index, by how many of the right buyers the partner reaches; data and co-development partnerships act
    through build work (the execution stage).
    For a won distribution partnership, give `monthly_leads`: the extra qualified prospects a month the
    partner sends this offer, from how many of the right buyers it reaches. The engine adds them to the
    offer's inflow, so leave `lead_rate` for the company's own channels.
- `competition`, at most one row, when the competitive picture changed: a short summary. Its effect shows
  up in win rate, churn, and blockers.

The engine rejects and retries a month that breaks these rules:
- `group_sizing` only for groups not yet fully sized; sized traits are fixed.
- `deal_updates` exactly once for each open deal, never for a decided one; an open deal's decision month is
  this month or later.
- A won supply partnership gives `ends_month`; other partnerships carry `monthly_value` 0.
