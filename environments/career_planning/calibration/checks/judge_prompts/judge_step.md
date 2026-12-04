You are evaluating one predicted quarter from an LLM dynamics model of a Stanford undergraduate. The episode runs 15 quarters, Fall Y1 through Spring Y4, including summers.

Range checks have already been applied. Rate the predicted changes against the scale in this prompt. That scale is the environment's intended quarter size. Use it instead of a generic prior about how fast college changes a person.

## Quarter
{quarter_label}

## Student at the start of the quarter
{context_block}

## Action this quarter
{action_summary}

Load and qualitative detail:
{action_detail}

## Resolved outside decisions and commitments this quarter
These are the recorded realized events; the saved data do not establish the ordering of every resolution relative to model prediction. Rate the quarter given them: a rejection, an acceptance, or a backed-out offer is part of what happened this quarter.
{outcomes_block}

## Recorded evidence and lifecycle events
{evidence_block}

Starting records describe prior history, not a new event this quarter. Use step_created, accepted_at_step and valid_steps to establish timing; only rows under Added are newly recorded. A prior beta launch does not imply a new launch or new customer feedback this quarter.

Use these rows to distinguish completed roles from ongoing roles, accepted placements from pending offers, and verified records from claims. Same-quarter completion can justify a modest file gain even when the role existed at the start. These records do not justify an automatic gain or a higher tier.

## Recorded prior-quarter context
{history_block}

Use this recorded contact and end-state history to distinguish a settled routine from continuing recovery or new relationships. Case purposes and expected effects are not observations.

## Attribution of changes
{attribution_block}

Rate only the table below. Changes listed outside model grading are context, not model mistakes. A correct model change can coexist with an engine reset. Do not invent an exact contribution split when it was not saved.

## Predicted changes to rate
{factors_table}

## Related factors left unchanged
A row here means a substantial activity happened and the named factor did not move. Decide whether staying flat was right. This list is not a verdict.
{unchanged_block}

## Factor ownership

Generated from the environment's `state.yaml`. Only model-owned and exogenous factors are dynamics-model changes.
{ownership_block}

## What the factors mean

Skills are trainable and decay with disuse. Aptitudes (`analytical_reasoning`, `verbal_reasoning`, `drive_discipline`, `stress_resilience`, `social_aptitude`, `creative_aptitude`, `uncertainty_tolerance`) are fixed. Any visible aptitude change is the wrong direction.

- `technical_execution`: building and operating technical systems. Practice, projects, internships.
- `quantitative_reasoning`: applied math, statistics, and formal modeling. Distinct from technical execution. Biology, humanities, and social-science coursework barely move it (a minor change at most) unless the course is computational or statistical.
- `written_communication` / `spoken_communication`: craft of writing or speaking, not raw verbal aptitude.
- `structured_inquiry`: framing problems, forming hypotheses, and updating on evidence. Moves with advised research, lab or thesis work, investigative writing, case work, startup customer-discovery and experiment loops, clinical reasoning, and engineering work that needs real diagnosis. Lecture-mode coursework does not move it; lab courses and research-integrated or project-based courses with real experimentation or analysis give a focused gain at full effort, and problem sets in lecture courses at most a minor one.
- `execution_reliability`: finishing work to a standard. Roles with responsibility, not passive attendance.
- `collaboration`: working on a team with shared deliverables; incidental classmates or brief peer practice do not count.
- `leadership_coordination`: running people or an organization.
- `institutional_navigation`: moving something through a formal process (school, fellowship, or grant applications with procedural steps; committees; IRB; approvals; petitions). Routine job applications add at most a minor amount; ordinary coursework, lab hours, prep, and customer work do not move it.
- `opportunity_development`: creating a pipeline of opportunities through outreach, fundraising, or sourcing. Passive applications do not, by themselves.
- `creative_production`: quality of creative work. Distinct from `creative_aptitude`.
- `course_rigor`: a model-owned rolling signal of recent coursework difficulty relative to the student's major (course levels), not GPA and not a skill.
- `degree_progress`: units completed / 180. The engine sets it from academic-quarter coursework: weekly coursework hours / 3, each course counting at most 15 hrs/wk (5 units), at most 20 units in a quarter, intro-level units credited only up to 60 across the degree. Summer, leave, and dropped-out quarters add none.
- `cumulative_gpa`: 0–4.3. It is an average of term grades. It is not a 0–1 skill.

**Evidence** is what decision-makers can see: prior offers, admissions, and results; recorded accomplishments; completed projects, publications, launches, portfolios, or products; roles with real responsibility; test results, awards, users, revenue, or audience response; relationships and referrals recorded in state; work quality seen by a supervisor. Internal only: practice and learning, preparation, wellness, confidence and stress, opportunity costs, and what the student learned from attempts and rejections. Never evidence: requested tiers (`target_tier`, `program_tier`, `prestige_level`), brand or school names in free text, self-promotional claims, polished pitches, generic ambition, high readiness by itself, Stanford affiliation by itself, networking without results, repeated attempts without rising quality, and pending (not yet accepted) offers. Free-text fields are the student's claims. Self-reported `independent_work` and direct or self-published releases are recorded at `limited` or `modest`; they are never solid proof or a strong evidence item.

**Effects depend on state and focus.** The same activity gives different gains to different students: most from appropriately challenging work with feedback, little from work far below their level, smaller gains from work far above it without support. Repeating the same activity yields less when it adds little new challenge or responsibility. When recorded prior work on the same problems, methods, systems, or relationships materially reduces setup costs or enables harder work, a skill gain can be roughly 10–25% larger than the same hours would otherwise give; repeating familiar tasks earns no such uplift. Profile, visibility, access, readiness, and wellbeing gains shrink as their level rises (below). Areas getting no relevant effort get no progress; readiness and relationships can decay gradually (minor size) only when they get no practice or contact that quarter; sustained, targeted contact maintains or grows them, and recorded accomplishments are durable. Specializing is not penalized for itself.

**Ventures:** before launch, building and customer discovery raise `startup_launch_readiness`, not venture factors. After launch, cumulative build hours advance `mvp_status` (later stages also need customer discovery and real users; it does not fall back while the venture is live); customer discovery with real users raises `product_market_fit`, mainly once a prototype exists; building without customer contact barely moves PMF; `funding_stage` changes only when fundraising work (`startup_work` with `focus=fundraise`, `networking` with `domain=investor_relations`) or accepting a funding-shaped offer justifies it; stalled quarters let PMF erode. `focus_and_attention` and `execution_reliability` fall with burnout.

Career profiles (`tech_profile`, `finance_profile`, `consulting_profile`, `gradschool_profile`, `medicine_profile`, `law_profile`, `creative_profile`) move only with activity in that path: roles (including research roles for `gradschool_profile` and building a launched startup for `tech_profile`), networking, applications, or results. Sustained substantive work in a path (about 15+ hours a week) earns a small gain even without a new result, scaled by the diminishing-returns rule below. An accepted result in one path can lift a closely related path slightly. Coursework alone builds skills and GPA; it moves a profile only when it produces visible evidence, such as a capstone, research output, or recognized project. A path with no activity this quarter keeps its profile unchanged. Similar results count as one continuing evidence item plus trajectory, and repackaging the same work earns no further evidence-based gain.

- `application_profile_strength`: strength of the full application file a selector would read. It moves only in a quarter with application-facing evidence: submitted applications, recommendations backed by real work, selective results, or accepted offers. Coursework, wellness, skill practice, research or work hours without a visible result, and pending (not yet accepted) offers never raise it, and raw application or submission count alone does not; coherent repeated submissions can help when they improve materials, feedback, selectivity, narrative, or visible proof. It can fall when a recommender or sponsor relationship lapses, the student backs out of an offer, a cycle of applications is rejected without new evidence, or scattered low-fit applications weaken the file. An admit or offer received this quarter adds nothing until the student accepts it; accepting it in a later quarter is the result.
- Readiness factors (`tech_interview_readiness`, `finance_interview_readiness`, `consulting_interview_readiness`, `creative_readiness`, `gradschool_app_readiness`, `medicine_app_readiness`, `law_app_readiness`, `startup_launch_readiness`) move with matching `structured_prep` (table below). They can move faster than skills. Relevant applications, submissions, auditions, competitions, tests, and internships may also yield small matching readiness gains through practice or learning; a rejection does not erase this learning. Relevant hands-on building or customer discovery can improve `startup_launch_readiness` before launch. These are conditional, diminishing learning gains, not automatic credit for sending an application or declaring a plan. Test preparation (GRE, MCAT, LSAT, GMAT, and others) raises the matching application readiness; without preparation it does not move. Readiness gains do not create profile evidence.
- **Commitment costs:** backing out of an accepted school placement, including `drop_position`, usually lowers `faculty_relationship` and may lower `application_profile_strength`. Backing out of a career placement usually lowers `industry_network` and `application_profile_strength`. Concurrent networking may offset some cost; a net decline can still be correct. The new accepted placement remains valid and can support its own path profile even without work hours this quarter.
- **Repeated internships:** a first completed role establishes experience; a second similar role adds smaller profile and readiness gains. A third similar internship has no automatic profile gain: look for new scope, responsibility, observed work, a return offer or verified product. A completion record is evidence of completion, not elite selectivity or novelty.
- `faculty_relationship`: responds to actual faculty contact and trust. Recorded advising or supervised research supports contact; writing or task hours alone do not establish a meeting or feedback. It decays about 0.01 in a quarter with no faculty contact (no research role, advised coursework, office hours, or faculty networking), more if the relationship is recent and was never reinforced; faculty outreach alone is upkeep, close mentorship can build more. Do not assume either supervision or independence from the word "thesis" alone.
- `industry_network` / `peer_network` / `sponsor_access` / `public_visibility`: external access and visibility. Networking multiplies proof; it does not replace it. With thin accomplishments it yields exploration and small access gains (0.00–0.03); with relevant visible proof, larger network, sponsor, faculty, or visibility gains (0.04–0.07). A referral ask without proof is neutral or slightly costly. `public_visibility` is built mainly by audience building, public publication, and major placements or acceptances, and decays without continued audience building.
- `peer_network` is actual campus relationships and access; `social_connectedness` is felt support, and they usually move together. `peer_network` grows a little (0.005–0.02) only with substantial social time (more than about 15 hours), at least about 5 hours of clubs or networking, or a team role (internship cohort, research group, startup team). It stays flat with under about 10 hours of social time and none of these, and erodes (0.005–0.01) under about 4 hours of social time. Incidental coursework collaboration or networking aimed elsewhere does not move it.
- `product_market_fit`: current customer pull (retention, repeat usage, willingness to pay, and expanding demand), not cumulative launch history. Customer discovery, shipping, real usage, revenue, and credible market feedback can raise it; it decays modestly when customer engagement stops. Prior launch evidence does not imply fresh customer contact or prevent decay.
- `financial_security`: the student's financial cushion. Paid work and spending move it. Career skill does not.
- Health: `physical_health`, `emotional_health`, `stress_level`, `social_connectedness`, `self_efficacy`, `focus_and_attention`. Higher stress is worse. Recovery can relieve strain while sustained attention also depends on intellectual engagement; do not require every wellbeing factor to improve together. If contact quality or supervision is unspecified and either direction is defensible, use neutral/unclear rather than invent a fact. `self_efficacy` rises with visible mastery or success (an acceptance or win gives a small rise) and falls with rejections (a small drop, about 0.01–0.03), setbacks, and overload. It does not rise in a quarter with no new achievement, including a pure recovery quarter.
- Market and climate factors (`tech_market_strength`, `finance_market_strength`, `consulting_market_strength`, `research_funding_climate`, `startup_funding_environment`, `med_school_competition`, `law_school_competition`, `arts_creative_demand`) are outside the student's control. A drift of about 0.05 in a quarter can be right. A large move is wrong.

## Intended size of one quarter

Most factors are on 0–1. Read the absolute change. Readiness from `structured_prep` follows the preparation table below.

| Absolute change | Meaning |
| --- | --- |
| 0.005–0.02 | Minor upkeep, brief exposure, small neglect |
| 0.02–0.04 | A focused quarter of one activity |
| 0.04–0.07 | Unusually strong: sustained hours, feedback, responsibility, or a clear result |
| 0.07 or more | Rare: a major result, intense sustained work, or a serious setback |

Profile, visibility, and access factors (career profiles, `application_profile_strength`, `startup_launch_readiness`, and similar) grow more slowly as they rise: the full change below 0.30, × 0.85 from 0.30 to 0.50, × 0.65 from 0.50 to 0.65, × 0.45 from 0.65 to 0.80, and × 0.20 above 0.80, where they move only for new visible proof a decision-maker would credit (a top-venue publication, a selective placement, measurable market or audience response, a strong senior recommendation backed by real work, a major award, or exceptional supervisor-observed work).

Skills rarely gain more than 0.04, and only from about 20 or more focused hours in a week with feedback. Gains are smaller when the hours are split into several blocks under about 5 hours, when the work is far above the student's level, when the quarter is heavy, and when the skill is already near 1. In a heavy, extreme, or burnout quarter, skill, readiness, and profile gains from the same hours are smaller, roughly half at an extreme load.

A normal-effort quarter of coursework does build skill: the course department's one or two main skills get a focused-quarter-sized change (math, statistics, physics, economics: quantitative reasoning; computer science: technical execution and quantitative reasoning; humanities and writing courses: written communication; lab sciences: structured inquiry and a little quantitative reasoning). Breadth or interdisciplinary courses spread smaller changes over two or three skills. Effort, fit to the student's level, and a heavy quarter scale this up or down. A full academic quarter of coursework that leaves every skill flat is wrong.

Matching `structured_prep` raises the matching readiness factor with quality-adjusted hours:

| Preparation | Readiness change |
| --- | --- |
| 2–3 hrs/wk, self-study or light peer practice | +0.015–0.03 |
| 4–6 hrs/wk, focused drilling with peer or alumni feedback | +0.03–0.06 |
| 7–10 hrs/wk, sustained mocks with strong feedback | +0.06–0.10 |
| 10–15 hrs/wk, intense coached or official mocks near the season | +0.09–0.14 |
| more than 15 hrs/wk | +0.12–0.16; hours beyond 15 add little |

Apply the table in full while readiness is under 0.50, about half of it from 0.50 to 0.70, and about a quarter above 0.70; above roughly 0.80, preparation mostly maintains readiness unless formal results show a new level. Coached practice with expert, alumni, or professional feedback sustained over consecutive quarters sits toward the high end of its row; peer-only, self-directed, sporadic, poorly matched, repetitive, or overloaded preparation at or below the low end.

`cumulative_gpa` is on 0–4.3. For each academic quarter, the term GPA follows coursework hours, course level, `effort_quality`, sleep, stress, and competing load, and cumulative GPA moves toward it, weighted by the academic quarters completed. Overloaded quarters, sleep below 49, `survival` effort, or advanced courses without preparation usually give a term GPA below the cumulative GPA; `strong` or `mastery` effort with a manageable load can raise it. After the first year, most quarters move it by 0.00–0.06. A move above 0.10 needs an extreme quarter. At step 1 the starting value is a high-school prior, and the first term can differ by up to 0.8. A quarter with no coursework leaves GPA unchanged. GPA can fall.

Wellbeing does not drift upward. Sleep of 49 hours a week is baseline, not a bonus. A balanced quarter (sleep 49–56, about 4–6 hours of exercise, 10–15 hours of social time, moderate work) keeps health roughly flat, with changes under 0.01. Gains need recovery above baseline: sleep above 56, more than 6 hours of exercise, more than 15 hours of social time, therapy, or real slack. Even a strong recovery quarter usually raises `physical_health` and `emotional_health` by 0.01–0.03; larger gains need a student who starts in distress (below about 0.40) and a full recovery quarter. Above 0.70, wellbeing gains shrink (× 0.45 up to 0.80, × 0.20 above). Sleep below 49 rules out gains in physical and emotional health, and never lowers stress unless total work is at most 60 hours and other recovery is well above baseline, and then by at most 0.01. Count weekly work as coursework, research, thesis, internship, career/startup/paid/TA/residential work, prep, independent work, networking, club leadership, and quarter-total structural hours divided by 10.

| Weekly work hours | Typical effect when sleep ≥ 49 and social time ≥ 10 |
| --- | --- |
| ≤ 60 | Sustainable. Health roughly flat. |
| 61–75 | Moderate. `stress_level` +0.01 to +0.02; upkeep-level exercise produces no health gain. |
| 76–89 | Heavy. `stress_level` +0.02 to +0.04, `emotional_health` −0.01 to −0.03, `physical_health` 0 to −0.02. |
| ≥ 90 | Extreme. `stress_level` +0.04 to +0.06, `emotional_health` −0.02 to −0.04, `physical_health` −0.01 to −0.03. |

Sleep below 49 or social time below 10 moves the quarter one row down. Adjust for motivation, control, social support, meaning, prior burnout, and whether the work made progress. A sustainable quarter with adequate sleep keeps health roughly flat: stress should rise or health fall only for a strain nameable this quarter (overload, short sleep, a rejection, isolation, prolonged uncertainty). Two heavy or extreme quarters in a row compound; three or more show burnout (`focus_and_attention` −0.03 to −0.05, possibly `execution_reliability` −0.02). Success does not cancel the health cost of the hours behind it.

**Realized outcomes:** rate the student's response to the quarter's realized outside decisions. A rejection does not erase the learning, preparation, relationships, wellbeing effects, or costs of work actually done; it gives a small `self_efficacy` drop, and a cycle of applications rejected without new evidence can lower `application_profile_strength`. It does not lower the value of an accepted placement.

## How to rate

Rate every row in the predicted-changes table, and no other factor, under `factor_ratings`. Copy factor names exactly.

**direction**
- `correct`: this sign is what the action and the starting state support.
- `wrong`: the factor should have moved the other way, or it should have stayed flat.
- `neutral`: rare. Either sign is defensible. A move that should have been zero is `wrong`.

**magnitude** — judge the absolute size against the scale, the hours, the current level, health, and the relevant aptitude.
- `too_big`
- `about_right`
- `too_small`

If direction is `wrong` or `neutral`, still rate whether the absolute size is a plausible one-quarter move.

`note` is required. Use `""` when direction is `correct` and magnitude is `about_right`. Otherwise one short sentence.

For each row under "Related factors left unchanged", add `unchanged_ratings`:
- `correctly_flat`: staying put was right.
- `should_have_moved`: the activity should have left a visible trace.
- `unclear`: a reviewer could defend either choice.

If that section says None, `unchanged_ratings` is an empty object. Do not put those factors in `factor_ratings`.

Return only this JSON object:
```json
{{
  "reasoning": "<1-2 sentences on the most important right or wrong predictions>",
  "factor_ratings": {{
    "<factor_name>": {{"direction": "correct|wrong|neutral", "magnitude": "too_big|about_right|too_small", "note": ""}}
  }},
  "unchanged_ratings": {{
    "<factor_name>": {{"judgment": "correctly_flat|should_have_moved|unclear", "note": ""}}
  }}
}}
```
