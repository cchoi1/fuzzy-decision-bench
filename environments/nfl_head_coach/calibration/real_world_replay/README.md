# NFL historical replays: development tenures

The five real coaching tenures the dynamics prompt (`../../dynamics/prompts/main.md`) was
developed on. Use them for diagnosis and tuning. The five held-out tenures that test whether
those changes generalize are in
[`validation/nfl_head_coach/replay/tenures/`](../../../../validation/nfl_head_coach/replay/tenures/),
which also documents the folder layout and the blind protocol; both sets were built the same way.

| Replay | Window | Real titles | Shape |
|---|---|---:|---|
| `belichick_new_england_patriots` | 2010–2019 | 3 | dynasty |
| `reid_kansas_city_chiefs` | 2016–2025 | 3 | dynasty |
| `payton_new_orleans_saints` | 2006–2016 (10 seasons; 2012 suspension excluded) | 1 | title in the fourth season |
| `jackson_cleveland_browns` | 2016–2018 | 0 | fired eight games into the third season |
| `patricia_detroit_lions` | 2018–2020 | 0 | fired eleven games into the third season |

Each folder holds `opening_state/init_states.yaml`, `authored_actions.json`,
`action_evidence.yaml`, `ground_truth.yaml` and `provenance.yaml`, as in the held-out set.

## Running and scoring

```bash
bash environments/nfl_head_coach/calibration/run.sh --part replay            # paid, seeds 42-46
bash environments/nfl_head_coach/calibration/run.sh --part replay --dry-run  # no API calls
python -m validation.nfl_head_coach.replay.run score --split dev --runs RUN_DIR
```

`recorded_runs/traces.json` holds the recorded development runs (gpt-5.5 dynamics, seeds 42-46;
the season results and the post-season state fields the scorer reads).
`validation/nfl_head_coach/validate.sh` prints them alongside the held-out rows. Payton and Patricia have four seeds: on seed 45 both tapes
reach a season whose plan the engine rejects as over the cap, and a rejected tape action stops
the episode rather than being replaced.
