# Trajectory viewer

`fuzzy-bench viz` indexes trajectory JSON and serves this viewer. The page
shows the agent system prompt, per-step observation and prompt, agent reasoning,
submitted action, dynamics reasoning, state changes, events, warnings, and raw
records. Trajectory files stay where they are. The command only writes
`manifest.json`, which is gitignored.

From the repository root:

```bash
fuzzy-bench viz
```

That indexes `traces/` and prints a local URL. Pass a file or a directory to
view one run:

```bash
fuzzy-bench viz traces/startup
fuzzy-bench viz traces/smoke/my_domain.json
```

`--no-serve` writes the manifest and exits. Open the printed URL rather than
the HTML file directly: the viewer loads JSON with `fetch`, which browsers
block on `file://` pages.

## Website

The same viewer is published as a static site with the paper's seed-0
trajectories (every policy model in `models.yaml` plus the scripted lower bound
and privileged-search upper bound, for each environment's paper cases).
`site_data/` holds the slimmed copies: gzipped JSON in which each step keeps the
prompt (long ones truncated with a note), reasoning, action, raw response,
dynamics reasoning and details, events, warnings, utility, and a field-level
state diff instead of full before/after states.

Rebuild the data from full trace folders (a `.tar.zst` archive also works as a source):

```bash
python trajectory_visualizations/build_site.py slim \
  --source career_planning=PATH/TO/career_planning \
  --source nfl_head_coach=PATH/TO/nfl_head_coach \
  --source startup=PATH/TO/startup
```

Assemble and preview the site:

```bash
python trajectory_visualizations/build_site.py assemble
python -m http.server -d trajectory_visualizations/site_build 8000
# open http://127.0.0.1:8000/
```

The assemble step puts the project page (`website/`) at the site root and the
viewer under `trajectory_visualizations/`; without `website/index.html` the root
redirects to the viewer.
