# Stage: execution

Judge how well the team's work turned into product progress, and how the team changed this month.

- `build_efficiency`, one row per build row listed under "This month": how much of each raw hour becomes
  durable progress. The engine multiplies raw hours x share x efficiency and adds them to the product;
  readiness is computed from those hours against the product's difficulty, so you never set readiness.
  Raw hours are already weighted by skill (engineers by team strength, founders by their engineering or
  research skill), so efficiency is not about how skilled the team is in general.
  Efficiency is about 1.0 for a capable team working on the main blocker customers report (the offers'
  `top_blockers`, lost deals, churn). It falls toward 0.2 for work aimed at the wrong problem, work spread
  across too many targets, work that needs a kind of skill nobody has (research work done by product
  engineers, payments compliance with no one who has done it), or work starved of compute or data the
  `product_spend` does not cover. It can exceed 1.0 (up to about 1.5) for an exceptional team on the right
  problem with what it needs. Won data and co-development partnerships in `customer_deals` count here, for
  the work they serve: data the product needed, or a partner building alongside the team. A target that names the blocker in words but would not fix it is not
  efficient.
  On a usable product, when a row's target names concrete customer blockers (reported problems, missing
  capabilities lost deals cite, reliability gaps; one, or a few the team works on together), give
  `hours_to_resolve` the first time the row appears: the effective hours fixing all of them takes, about 2-15%
  of the product's difficulty for each ordinary fix and more for a deep one. It is fixed once judged; later
  values are ignored. Give null for a target that is vague ("improve the product", "polish"), a list of every
  known issue, or not a blocker customers have. The engine adds the row's effective hours and marks
  the blocker resolved when they reach the size ("This month" lists blockers being fixed and resolved).
  "This month" lists the blockers customers reported, each with a `blocker_id`. In `blocker_ids`, name the ones
  this row's work, once done, would remove for the customers who raised them: one, or a few the work fixes
  together. Judge the work, not its wording: a target described in the team's own words fixes a blocker if the
  work would remove it, and a target that repeats a blocker's words without work that would fix it does not.
  Give an empty list for work that fixes none of them (upkeep, polish, features nobody reported). Size
  `hours_to_resolve` for the blockers named together, the first time the row names them.
  When a row's target aims at a research result (a benchmark score, a proof, a paper, a model or open-source
  release), give `hours_to_result` the first time the row appears: the effective hours to a first result others
  could cite, judged from the target's ambition and the team's research record (a strong research team needs
  fewer). The engine adds the row's effective hours and makes the result due when they reach it.
- `product_judgments`, one row per product: `difficulty_hours` when the product is new, revised, or has
  none (otherwise null keeps it); `quality` once readiness is 0.5 or more (null before); and a sentence of
  evidence. The engine keeps a revised product's effective hours, so a revision's `difficulty_hours` is the
  hours the revised product needs in total, counting only past work that still serves it: hours spent on scope
  the revision drops or replaces add to its difficulty, since that work no longer moves this product forward.
  Narrowing a product to the part already built can raise readiness; narrowing it to escape unfinished work
  does not. Quality is the product's standing against what customers could use instead, and it moves with
  what customers do, in either direction. Hours spent do not raise it by themselves, and competitors' launches
  do not lower it by themselves: both count through customers. Read the customer evidence listed under "This
  month", per customer rather than by count: how many customers there are depends on marketing and sellers,
  so more customers bought by more spend or more sellers is not a better product. Steady churn, steady win
  rates and steady expansion mean the product is holding its position, even while competitors ship, and its
  quality stays where it is. It rises when customers visibly prefer it: a blocker customers reported is fixed,
  win rates at an unchanged price or retention improve, a notable release is adopted. It falls when
  customers leave or choose others: churn rising, win rates falling, outages, a product spread thin. A
  rating above strong (1.75) needs customers visibly preferring the product, not hours spent. A new product
  sold to customers the company already serves starts from the standing of the product it replaces or sits
  beside for them, since they compare it with what they had, and moves from there with evidence; a revised
  product's quality is the revised product's, not the old one's.
  A customer blocker the engine marked resolved is the product evidence quality needs: the fix shipped and the
  customers who raised it now have it. Raise quality for each resolved blocker, by about 0.05-0.1 for a minor
  one and 0.1-0.25 for the main reason buyers chose others, in the month after it resolves, without waiting for
  win rates to move first (they follow quality). Lower it only when customers show the fix did not land (churn
  or win rates worsening after it). Hours on targets that resolve nothing still do not raise quality.
- A research result the engine lists as due under "This month" happened: report it in `research_results`,
  describe what the work reached, and judge whether it is public this month and its significance (minor,
  notable, major) from what it shows. Other months follow the rule below.
- `research_results`, only when this month's work on a build row produced a discrete result others could
  see or cite: a benchmark score, a proof, a paper, a model or open-source release, or a demonstration. Most
  months have none; results are lumpy. Whether one comes depends on the team's research skill, the compute
  and data `product_spend` covers, the effective hours already spent on the target against how hard it is,
  and whether the target is achievable at all. Say whether it is public this month and how significant it
  is (minor, notable, major). A result is an outcome you judge, not something management can declare; it
  does not change readiness, which still comes only from hours.
- `hiring`, one row per function with open roles or possible departures: hires who start this month (at
  most the open roles) and employees who quit. Fill speed depends on founder time on `recruit`, the salary
  offer against market, founder reputation, the founders' recruiting_leadership skill, stage, and how hot
  the market is for that role. Founder recruiting time matters most below about 30 people; past that,
  recruiters and hiring managers do most of it, so capacity grows with the team (see the headcount anchors
  for monthly hires as a share of headcount, which fall as the team grows: a larger team needs more
  recruiters, onboarding and managers for each hire). Open roles are demand, not a ceiling to discount: a
  well-funded company with a strong brand and open roles far above its staff keeps hiring in the upper part
  of the band for its size while the gap persists. A share of a handful of people is
  near zero, so a small team that has just raised enough for a large plan is judged on the absolute level
  in the headcount anchors instead: with competitive offers, founders recruiting, and a market that wants
  to join it, it adds several people a month until the roles are filled. With little cash or runway, hiring
  slows whatever the plan says. Departures depend on morale.
- `key_person_updates`, for each search in progress and any founder or executive who changes: whether a
  search fills (give their background and skills), continues, or fails, whether an active person leaves,
  and skills for any active person who has none yet. Skills are eight 0-1 scores
  judged from their background (0.5 = competent professional): engineering, research, product_design,
  sales, marketing, fundraising, recruiting_leadership, operations. They move only slowly with experience. Executive searches usually take two to four
  months; strong candidates join companies with momentum and competitive offers.
- `team_condition`, exactly one row: each function's strength at what the company needs now, morale
  across founders and employees, and founder reputation. Morale falls with layoffs, missed goals, short runway, and
  co-founder conflict; it rises with traction and good financings. Reputation moves with visible results.
  Running the company takes founder time: "This month" shows the share founder_focus leaves for it, the
  employees, and the executives who share the load. A handful of people needs little; past about 20-30 people,
  priorities, one-on-ones, hiring managers, and decisions need real founder or executive time, and more as the
  team grows. When founders leave little or none of it and no executives carry it, judge what follows: unclear
  priorities and slow decisions lower morale and function strength and raise departures over the following
  months, and onboarding slows. Executives who run their functions carry much of the load; founders of a large
  company with strong executives need less of their own time for it.
- `strategy_judgments`, only when management changed the strategy: whether the change is a refinement, an
  adjacent pivot (same customer or same product), or a full pivot.

The engine rejects and retries a month that breaks these rules:
- `quality` is null below 0.5 readiness and required at 0.5 or more.
- `research_results` only for this month's build_focus rows, at most one per row.
- `strategy_judgments` only in a month management changed the strategy.
- `key_person_updates` only for searching or active people, never departed ones; skills always list all
  eight scores.
- Every row has every required field, including `evidence`.
