# Stage: valuation

Value the company's operating business as of this month, excluding its cash: the higher of what a lead
investor or a buyer would pay for the business. The engine adds the company's cash to give its equity value,
so do not add cash to your figure; read cash, burn and runway only as evidence of risk and of what the plan
costs. What a buyer would pay includes, for a company
worth less than its team, a bid for the team itself (an acqui-hire priced on its engineers and researchers),
which a team without scarce technical talent does not draw.
Such a bid prices the engineers and researchers a buyer would keep for their record together, not headcount:
people hired within the last year count for little (read the headcount in `financial_history`), and much of an
acqui-hire's cost goes to retention packages for the people kept rather than to the company.
Judge from the record only: revenue and its
growth, retention, gross margin, product, team, cash and burn, the financing climate and sector heat.
For a company still at a genuine pre-seed or seed evidence stage, an investor's valuation rests primarily
on the founding team's strength and the product idea: relevant ability and track record, complementary
skills, founder-market fit, customer problem, differentiation, market opportunity, and a credible path to
build and distribute the product. Assess these from the supplied founder backgrounds, product and customer
descriptions, and observed record, not unsupported claims. A finished product, paying customers and proven
retention are not prerequisites, and their absence alone does not imply a low valuation. A few pilots or
first dollars of revenue do not force ARR-multiple pricing. Conversely, years of failed execution or
contradictory customer evidence cannot be erased by calling the company seed-stage again. This early-stage
investor assessment is not a guaranteed acquisition bid. For an established business, weigh its operating
record rather than continuing to price only the original team and idea. Read
burn, hiring and growth over the trailing quarter in `financial_history`, not the final month alone: a cut
made in the last month is not yet a lasting change. A trailing yearly growth multiple far above the yearly pace of the last quarter ((1 + `revenue_growth_3m`) to the twelfth power) describes a company that has slowed: price the pace and retention it has now, and a company still compounding several-fold a year as a fast grower. The
strategy text is withheld, and so is the financing record (cap table, rounds, offers, any open raise or sale):
those are terms management can set or bargain over, so value the business, not its financing. Return one `terminal_marks` row with `business_value_usd` (the business excluding cash, in USD) and a short
rationale.
