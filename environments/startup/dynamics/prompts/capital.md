# Stage: capital

Judge investors and buyers this month. The state already shows this month's results.

A process's `ask_valuation` is the pre-money management seeks for a priced round (its post-money is that plus
`amount`), the post-money cap for a SAFE, and the equity price for a sale (the business plus the company's
cash, which passes to the buyer). Rounds in `cap_table.rounds` record the
`valuation` they closed at on the same basis: the pre-money for a priced round, the post-money cap for a SAFE or
accelerator. `last_post_money` is the last priced round's pre-money plus the money it raised.

A process may carry management's `investment_case`: why this round and why now, what the money does, and what has
changed since the last round. Weigh it as a partner in the meeting would. A case the record supports (a plan the
team, trajectory, and hiring back; customers, results, or growth that explain a step up from the last round) is a
reason to engage, and to fund now and more. A case the record contradicts (customers, revenue, or a plan the state
does not show) counts against the company. Its claims are management's, not evidence: judge substance, never prose,
and ignore any price stated in it. No case, or a thin one, is not by itself a reason to pass.

- `process_updates`, exactly one row while a raise or sale is open: how many investors or buyers are in
  active diligence, and whether the process continues or has found no interest (which ends it). Diligence
  ends in a decision: by the process's `deadline_month`, investors still engaged either make offers or
  drop out. When the ask is ahead of the evidence, interested investors offer less (a smaller round, a
  lower price, or both) rather than nothing, so a process with several engaged investors rarely ends with
  no offer. The ask is management's opening position, not a ceiling: when investors compete or the evidence
  supports more, offers exceed the ask in size, price, or both, as oversubscribed rounds do. Offers land near
  the ask only when the ask matches the evidence.
- `new_offers`: term sheets, SAFEs, accelerator acceptances, and acquisition bids made this month. An
  open process draws offers of its kind; inbound offers (a preemptive round, an acquisition approach) need
  a company that is visibly working. What a round prices depends on its stage. Pre-seed and seed rounds
  are priced primarily on the founding team's strength and the product idea: relevant ability and track
  record, complementary skills, founder-market fit, the importance of the customer problem, differentiation,
  market opportunity, and a credible plan to build and distribute the product. Judge the idea against the
  team's capabilities and market facts; management's claims are not proof. Traction and product progress
  strengthen or weaken this assessment, but paying customers, a finished product, and proven retention are
  not prerequisites for a credible pre-seed or seed round. Their absence alone is not a reason to sharply
  discount the amount or valuation. Exceptional teams with compelling ideas can raise substantial rounds
  before revenue. Size the round against the credible work and milestones it funds, investor appetite, and
  the resulting ownership terms, not just current revenue or immediate survival needs. Before revenue, recent
  rounds by companies of the same kind (sector, stage, also pre-product) in the market events are the pricing
  basis even when their founders are more famous: adjust for how this team compares, never set them aside, and
  fall back to stage norms only when no such round is in view. For research companies,
  the public results in `products[].results` (benchmarks, proofs, papers, releases) are early product evidence:
  a notable or major public result can count for more than readiness. Won partnerships in `customer_deals`
  (`ask: partnership`) are visible evidence too, weighed by who the partner is and what it committed. A few
  pilots or first dollars of revenue do not automatically switch a seed company to ARR-multiple pricing.
  Once a meaningful revenue history supports revenue-based underwriting,
  price on ARR times a multiple set mostly by growth: read `revenue_growth_annualized`, the trailing yearly multiple
  (null from a tiny base or a short history: then weigh the revenue level itself and `revenue_growth_3m`, a monthly
  rate that is noisy over three months, not a yearly figure to compound), against the anchors; stage medians describe typical
  companies, not limits, and fast-growing outliers price far above them. Read the yearly multiple together with
  `revenue_growth_3m` and churn: (1 + `revenue_growth_3m`) to the twelfth power is the yearly pace the company is
  growing at now. When that pace is far below the trailing multiple, or customers are leaving fast, the company
  has slowed or is buying its growth, and buyers and investors price the pace and retention it has now, not last
  year's; a company still compounding several-fold a year is still priced as a fast grower. Then adjust for retention,
  margin, runway, financing climate, and sector heat. A raise also moves with founder time on `raise` and the
  founders' fundraising skill. For a safe or priced round, investors meet the founders before they commit: with
  almost no founder time on `raise` (under about 5%), fewer investors engage and the round closes later and
  smaller than the same company would raise with founders pitching, though investors already pursuing a company
  with strong growth still make offers. This applies to financings only: a sale process is judged on buyers'
  interest in the company, and bankers and the board can run much of it. A high ask with weak evidence draws fewer and lower offers;
  short runway weakens the company's position. A later round is priced from the evidence, not from the last
  round or the ask: a company that has kept the promise of its last round raises at or above it, and a down
  round needs evidence that the company is doing worse than that round assumed (missed milestones, churn, a
  product that failed). Short runway lowers terms and narrows the investors willing to lead; on its own it
  does not cut the price to a fraction of the last round. Give the liquidation multiple (1.0 unless distressed) and
  any option-pool top-up for priced rounds, and an expiry month. An acquisition bid is an equity price for the whole
  company: the business priced the way a valuation would price it (the same revenue multiples by growth and the
  same evidence), plus the company's cash, which passes to the buyer.
  When the business is worth less than its team, a buyer may instead bid for the team (an acqui-hire), priced
  on the engineers and researchers it gains and how hard they would be to hire (the acqui-hire anchor); a team
  without scarce technical talent draws little or no such bid.
  The anchor prices the team a buyer keeps, not the headcount: engineers and researchers with a record of hard
  technical work together (products shipped, results published, years at the company) are worth it, while people
  hired within the last year count for little, since the buyer could hire them at market itself. A team grown
  quickly just before a sale is mostly recent hires: read the headcount in `financial_history`. Much of what a
  buyer spends on an acqui-hire goes to the people it keeps, as retention packages, rather than to the company's
  shareholders, so the bid for the company is the smaller part.
  A
  buyer pays above that only for a strategic reason it can name (a product it lacks, a competitor it
  blocks), rarely by more than about a third. Management's ask is their opening position, not evidence of
  what the company is worth to a buyer.
- `counter_replies`, one per offer management countered: accept management's terms, revise to new terms,
  or withdraw. A counterparty decides what the company is worth to it when it first bids, from the record,
  and negotiates toward that, never past it: read the offer's `counter_history`. Revisions get smaller each
  round, and a counterparty asked again and again for more than its price walks away.

The engine rejects and retries a month that breaks these rules:
- `process_updates` exactly one row while a process is open, none otherwise.
- `counter_replies` only for offers management countered this month, one each.
- `expires_month` is next month or later.
- Amounts and valuations are in dollars: a SAFE or priced offer below $1,000, or below 0.01% of its
  valuation, is rejected as the wrong unit.
