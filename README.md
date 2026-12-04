# FuzzyDecisionBench

[![arXiv](https://img.shields.io/badge/arXiv-2612.02437-b31b1b.svg)](https://arxiv.org/abs/2612.02437)
[![Trajectories](https://img.shields.io/badge/trajectories-browse-4b3fa8.svg)](https://cchoi1.github.io/fuzzy-decision-bench/)

<p align="center">
  <img src="assets/teaser.png" alt="Evaluating Open-Ended Decision-Making With LLM-as-Environment: the title, and Figure 1, which shows the build and simulate stages" width="760"/>
</p>

## Install

Requires Python 3.10 or later. Install from a clone, in editable mode, so the
`fuzzy-bench` command finds `environments/`, `models.yaml` and `validation/`
in the checkout:

```bash
git clone https://github.com/cchoi1/fuzzy-decision-bench.git
cd fuzzy-decision-bench
python -m pip install -e .
fuzzy-bench --help
fuzzy-bench build validate career_planning   # offline schema check, no API calls
```

Optional extra: `.[human-eval]` for the Career Planning human-study judges.

Set the provider API keys needed by the selected models in `.env` or the shell.

## Run an evaluation

Every environment runs through one launcher, `fuzzy_bench/evaluation/run.py`.

Settings live in two files per environment:
- `environments/<env>/benchmark/manifest.yaml` (`run:` section): cases, seeds, the dynamics model and trace names.
- `environments/<env>/benchmark/bounds.yaml`: the lower-bound policy, the upper-bound method and budget, and
  any extra cases that only the bounds run.

The model roster and agent settings shared by every environment are in `models.yaml`.

### career_planning

```bash
fuzzy-bench eval career_planning plan
fuzzy-bench eval career_planning models --seeds 0,1,2
fuzzy-bench eval career_planning lower-bound
fuzzy-bench eval career_planning upper-bound
fuzzy-bench eval career_planning score --seeds 0,1,2
```

### nfl_head_coach

```bash
fuzzy-bench eval nfl_head_coach models
fuzzy-bench eval nfl_head_coach lower-bound
fuzzy-bench eval nfl_head_coach upper-bound
fuzzy-bench eval nfl_head_coach score
```

### startup

```bash
fuzzy-bench eval startup models
fuzzy-bench eval startup upper-bound
fuzzy-bench eval startup score
```

### YC-Bench validation

```bash
bash validation/yc_bench/validate.sh                              # offline: score a local sweep in traces/yc_bench
bash validation/yc_bench/validate.sh --run --stage comparison      # paid: rerun the 8-model sweep
```

## View trajectories

`fuzzy-bench viz` serves the trajectory viewer for your own runs under `traces/`:

```bash
fuzzy-bench viz                      # everything under traces/
fuzzy-bench viz traces/startup       # one folder or file
```

## Build your own environment

See [env-builder/README.md](env-builder/README.md).

## Contributing

New environments, fixes and leaderboard submissions are welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

If you use this code, the environments or the trajectories, please cite the
paper. [CITATION.cff](CITATION.cff) has the same metadata in machine-readable
form.

```bibtex
@article{choi2026llm-as-environment,
  title   = {Evaluating Open-Ended Decision-Making With {LLM-as-Environment}},
  author  = {Choi, Caroline and Band, Neil and Rui, Nick and Yang, Sandra and
             Kaya, Zeyneb and Schmidt, Ludwig and Ma, Tengyu},
  journal = {arXiv preprint arXiv:2612.02437},
  year    = {2026},
  url     = {https://github.com/cchoi1/fuzzy-decision-bench}
}
```

## License

MIT; see [LICENSE](LICENSE).
