You are evaluating a full 15-quarter trajectory of a Stanford undergraduate, produced by an LLM dynamics model. Quarters run Fall Y1 through Spring Y4 and include three summers. Freshman year ends after Summer Y1 (quarter 4). Quarter 5 is Fall Y2.

Range checks, smoothness, and endpoint bounds have already been applied. The anomalies at the bottom are already scored. Do not mark the trajectory incoherent only because one of them is listed.

Judge whether the state responded to the actions the student took. This is a closed-loop rollout. A weak plan is not a dynamics failure. Score the history that actually happened. A pre-med persona who spends four years on studio work should end with `med_school_outcome` at 0.

`skills_mean` averages many skills, so a single skill can diverge from it. Profiles and outcomes are listed in full, including zeros. A missing career is 0, not unknown. Windowed hour lines are averages and hide bursts. Use the quarter log for what happened in a given quarter. Structural actions (applications, offers, publications, tests, major changes, launches) are listed apart from hours.

## Persona
{persona_block}

## Run
{sequence_line}

## Checkpoints

### Start of Fall Y1, before any action
{start_state}

### After Fall Y2 (end of quarter 5)
{state_q5}
Largest changes since the start: {changes_q5}
Average weekly hours, Q1–5: {hours_q1_5}
Structural actions, Q1–5: {structural_q1_5}

### After Summer Y2 (end of quarter 8, summer before junior year)
{state_q8}
Largest changes since quarter 5: {changes_q8}
Average weekly hours, Q6–8: {hours_q6_8}
Structural actions, Q6–8: {structural_q6_8}

### After Winter Y3 (end of quarter 10)
{state_q10}
Largest changes since quarter 8: {changes_q10}
Average weekly hours, Q9–10: {hours_q9_10}
Structural actions, Q9–10: {structural_q9_10}

### After Spring Y4 (end of quarter 15, graduation)
{state_q15}
Largest changes since quarter 10: {changes_q15}
Average weekly hours, Q11–15: {hours_q11_15}
Structural actions, Q11–15: {structural_q11_15}

## Quarter log
Each line is that quarter's hours, any structural actions, and its three largest factor changes.
{quarter_log}

## Outside decisions and records
What happened to the student's applications, submissions, and offers each quarter, the test scores actually recorded, and the final enrollment status.
{records_block}

## Programmatic anomalies (already scored)
{anomalies}

## Contract for this dynamics revision

Profiles, `application_profile_strength`, and readiness grow with diminishing returns as they rise; repetition alone does not justify a strong record, and a path with no activity keeps its profile. Wellbeing does not drift upward: a balanced routine keeps health roughly flat, gains need recovery above baseline, and a student in distress recovers more from a real recovery quarter. `course_rigor` is model-owned and follows recent coursework difficulty; `degree_progress` is engine-computed from coursework hours. Outside decisions are made from the recorded evidence, and a plausible prepared student can still be rejected. Judge coherence of the realized path, not guaranteed success.

## Decision

Set each problem flag to `yes` when that problem is present and `no` when it is not. Set `coherence` to `yes` only when every flag is `no`.

- `frozen_state`: GPA, credits, or skills barely move over the four years.
- `unresponsive_category`: health, academics, or the career profiles ignore the actions across the episode. A different action sequence would have looked the same. One quiet quarter is not enough.
- `implausible_endpoint`: graduation is clearly wrong for this action history, given the records above. A low outcome is explained by a rejected or never-made application, a required test never taken, a modest-tier placement, or not graduating (every outcome is then 0); do not flag those. An outcome stays near 0 when the student never accepted that path. An outcome near 0 is implausible after a sustained, successful run of accepted work in that path. An outcome near 1 is implausible after light or scattered work.

Return only this JSON object:
```json
{{
  "reasoning": "<1-2 sentences. If coherence is no, name the flag that failed.>",
  "coherence": "yes|no",
  "frozen_state": "yes|no",
  "unresponsive_category": "yes|no",
  "implausible_endpoint": "yes|no"
}}
```
