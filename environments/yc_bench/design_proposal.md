# YC-Bench: design proposal

This environment re-hosts the YC-Bench startup task
with its programmatic simulator replaced by one LLM dynamics call. The policy runs an AI startup:
it reads company status, accepts client tasks, assigns employees and advances the clock. Initial
capital, commands, seeds and the funds metric follow upstream YC-Bench.

It is the controlled simulator-fidelity validation, not a normalized-scored leaderboard
environment. There is no scalar utility (`utility.yaml` has formula `0`), no scripted lower-bound
policy and no upper bound, so [environments/yc_bench/benchmark/bounds.yaml](benchmark/bounds.yaml)
is empty and `fuzzy-bench eval yc_bench lower-bound|upper-bound|score` exits with a message. Runs
are compared to upstream YC-Bench by funds at day 90 instead.
