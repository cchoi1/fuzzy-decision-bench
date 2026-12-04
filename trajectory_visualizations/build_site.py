"""Build the static trajectory website (GitHub Pages) from paper traces.

Two stages:

    # 1. Slim full traces into small JSON files (run locally; output is committed).
    python trajectory_visualizations/build_site.py slim \
        --source career_planning=PATH/TO/trajs/career_planning \
        --source nfl_head_coach=PATH/TO/trajs/nfl_head_coach \
        --source startup=PATH/TO/startup.tar.zst

    # 2. Assemble the site (project page from website/ at the root, viewer + slim
    #    data + manifest under trajectory_visualizations/) into site_build/.
    python trajectory_visualizations/build_site.py assemble
    python -m http.server -d trajectory_visualizations/site_build 8000

A --source is either an unpacked environment directory (<model>/<case>_seed0.json
plus bounds/<bound>/<case>_seed0.json) or a paper .tar.zst archive, which is
streamed member by member (requires the `zstd` binary) so nothing is unpacked
to disk. Only the policy models in models.yaml and the two paper bounds are
kept, at seed 0.

Slimming keeps what the viewer shows a reader: per step the observation and
prompt (long prompts truncated with a note), agent reasoning, submitted action,
raw response, dynamics reasoning and details, events, warnings, utility, and
the state change as a field-level diff. It drops full per-step state
snapshots, resume snapshots, raw dynamics calls, and token-level logs.

The assemble stage uses only the standard library.
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "site_data"          # committed slim data: trajs/<env>/<model>/<case>.json + manifest.json
BUILD = HERE / "site_build"        # gitignored assembled site
WEBSITE = ROOT / "website"         # project page served at the site root
VIEWER_FILES = ["index.html", "viewer.html", "index.js", "viewer.js", "styles.css"]
BOUNDS = ["lower_bound_scripted", "upper_bound_privileged"]
SEED = 0

PROMPT_LIMIT = 10_000
RESPONSE_LIMIT = 6_000
REASONING_LIMIT = 40_000
SYSTEM_PROMPT_LIMIT = 200_000
STRING_LIMIT = 4_000
DIFF_LIMIT = 200
LOCAL_PATH = re.compile(r"(?:/Users/|/private/|/home/|/tmp/|[A-Za-z]:\\\\Users\\\\)[^\s\"',;)]*")


# ---------------------------------------------------------------- helpers

def roster() -> list[str]:
    try:
        import yaml
    except ImportError:  # pragma: no cover
        raise SystemExit("slim needs PyYAML to read models.yaml")
    data = yaml.safe_load((ROOT / "models.yaml").read_text()) or {}
    return [str(m["dir"]) for m in data.get("models") or [] if isinstance(m, dict) and m.get("dir")]


def truncate(value, limit: int, label: str = "text"):
    if not isinstance(value, str) or len(value) <= limit:
        return value
    head = int(limit * 0.7)
    tail = limit - head
    omitted = len(value) - head - tail
    return (value[:head]
            + f"\n\n[... {omitted:,} characters of this {label} omitted in the website copy; "
              "see the full trace in the release archive ...]\n\n"
            + value[-tail:])


def cap(value, limit: int = STRING_LIMIT, max_items: int = 200):
    """Recursively truncate long strings and long lists."""
    if isinstance(value, str):
        return truncate(value, limit, "field")
    if isinstance(value, list):
        items = [cap(item, limit, max_items) for item in value[:max_items]]
        if len(value) > max_items:
            items.append(f"[... {len(value) - max_items} more items omitted ...]")
        return items
    if isinstance(value, dict):
        return {key: cap(item, limit, max_items) for key, item in value.items()}
    return value


def scrub(value):
    """Replace local filesystem paths in strings."""
    if isinstance(value, str):
        return LOCAL_PATH.sub("<local path>", value) if ("/" in value or "\\" in value) else value
    if isinstance(value, list):
        return [scrub(item) for item in value]
    if isinstance(value, dict):
        return {key: scrub(item) for key, item in value.items()}
    return value


def public(state):
    """Drop engine-private top-level keys (leading underscore) from a state."""
    if not isinstance(state, dict):
        return state
    return {key: value for key, value in state.items() if not str(key).startswith("_")}


def _list_key(items: list) -> str | None:
    """An id field shared by every dict in a list, so diffs survive reordering."""
    if not items or not all(isinstance(item, dict) for item in items):
        return None
    for key in ["id", *[k for k in items[0] if str(k).endswith("_id")]]:
        values = [item.get(key) for item in items]
        if all(isinstance(v, (str, int)) for v in values) and len(set(values)) == len(values):
            return key
    return None


def flatten(value, path: str = "", out: dict | None = None) -> dict:
    out = {} if out is None else out
    if isinstance(value, dict):
        if not value:
            out[path] = {}
        for key, child in value.items():
            flatten(child, f"{path}.{key}" if path else str(key), out)
    elif isinstance(value, list):
        if not value:
            out[path] = []
        key = _list_key(value)
        for index, child in enumerate(value):
            flatten(child, f"{path}[{child[key]}]" if key else f"{path}[{index}]", out)
    else:
        out[path] = value
    return out


def state_diff(before, after) -> dict:
    a, b = flatten(public(before) or {}), flatten(public(after) or {})
    paths = [p for p in dict.fromkeys([*a, *b]) if a.get(p, ...) != b.get(p, ...)]
    rows = [[p, cap(a.get(p), 600), cap(b.get(p), 600)] for p in paths[:DIFF_LIMIT]]
    return {"rows": rows, "total": len(paths)}


def startup_interim_value(state):
    """Python port of the viewer's startupInterimValue (provisional company value)."""
    if not isinstance(state, dict):
        return None

    def num(x, default=0.0):
        try:
            v = float(x)
        except (TypeError, ValueError):
            return default
        return v if v == v and abs(v) != float("inf") else default

    status = state.get("company_status") or {}
    if status.get("status") in ("acquired", "insolvent", "shut_down") \
            and status.get("equity_value_for_scoring") is not None:
        return num(status.get("equity_value_for_scoring"))
    history = state.get("financial_history") or []

    def run_rate(row):
        value = row.get("repeat_revenue_run_rate")
        if value is None:
            value = row.get("arr")
        return num(0 if value is None else value, None)

    def rates(rows):
        return [v for v in (run_rate(r) for r in rows) if v is not None]

    sustained = rates(history[-6:])
    repeat_arr = min(sustained) if sustained else 0.0
    rounds = [r for r in (state.get("cap_table") or {}).get("rounds") or []
              if r.get("instrument") in ("priced_round", "extension_or_bridge") and num(r.get("post_money")) > 0]
    if not rounds:
        return 10 * repeat_arr
    rnd = rounds[-1]
    pre = rnd.get("pre_money")
    pre_money = max(0.0, num(pre) if pre is not None else num(rnd.get("post_money")) - num(rnd.get("amount")))
    if rnd.get("repeat_arr_at_close") is not None:
        round_arr = max(0.0, num(rnd.get("repeat_arr_at_close")))
    else:
        closed = num(rnd.get("closed_month"), float("nan"))
        known = [r for r in history if num(r.get("company_age_months"), float("nan")) < closed]
        evidence = known[-6:] if known else history[:6]
        values = rates(evidence)
        round_arr = min(values) if values else 0.0
    return max(0.0, pre_money + 10 * (repeat_arr - round_arr))


# ---------------------------------------------------------------- slimming

STEP_KEYS = ("sim_step", "command", "reasoning", "response", "prompt")
RESULT_KEYS = ("type", "ok", "utility", "deltas_applied", "dynamics_reasoning", "dynamics_meta",
               "events", "warnings", "error")


def slim_step(step: dict, environment: str) -> dict:
    out = {key: step[key] for key in STEP_KEYS if key in step}
    if "prompt" in out:
        out["prompt"] = truncate(out["prompt"], PROMPT_LIMIT, "prompt")
    if "response" in out:
        out["response"] = truncate(out["response"], RESPONSE_LIMIT, "response")
    if "reasoning" in out:
        out["reasoning"] = truncate(out["reasoning"], REASONING_LIMIT, "reasoning")
    if isinstance(out.get("command"), dict):
        out["command"] = cap(out["command"], 20_000)
    result = step.get("result") or {}
    slim_result = {key: cap(result[key], 20_000) if key == "dynamics_reasoning" else cap(result[key], 2_000, 60)
                   for key in RESULT_KEYS if key in result}
    before, after = result.get("_gt_state"), result.get("_gt_next_state")
    if isinstance(before, dict) and isinstance(after, dict):
        slim_result["state_diff"] = state_diff(before, after)
    if environment.startswith("startup"):
        value = startup_interim_value(after)
        if value is not None:
            slim_result["interim_value"] = value
    out["result"] = slim_result
    return out


TOP_KEYS = ("final_utility", "system_prompt", "token_usage", "initial_state", "metadata",
            "terminated", "truncated")


def finish(top: dict, steps: list, environment: str, model: str, case: str) -> dict:
    metadata = dict(top.get("metadata") or {})
    final_state = metadata.pop("final_state", None)
    metadata.pop("initial_state", None)
    for key in ("state_init_dir", "resume_trace", "resume_step", "init_manifest", "forked_from"):
        metadata.pop(key, None)
    metadata.update({
        "env": metadata.get("env") or environment,
        "website_copy": "Slimmed for the website: per-step full states are replaced by a "
                        "field-level diff and long prompts are truncated.",
    })
    trace = {key: top[key] for key in TOP_KEYS if key in top and key != "metadata"}
    if "system_prompt" in trace:
        trace["system_prompt"] = truncate(trace["system_prompt"], SYSTEM_PROMPT_LIMIT, "system prompt")
    trace["metadata"] = metadata
    if final_state is not None:
        trace["final_state"] = cap(public(final_state), 1_000, 60)
    trace["website"] = {"environment": environment, "model": model, "case": case}
    trace["steps"] = steps
    return scrub(trace)


def slim_loaded(data: dict, environment: str, model: str, case: str) -> dict:
    steps = [slim_step(step, environment) for step in data.get("steps") or []]
    return finish(data, steps, environment, model, case)


class _Raw(io.RawIOBase):
    """Unseekable raw adapter, so tar stream members can be read line by line."""

    def __init__(self, handle):
        self.handle = handle

    def readable(self):
        return True

    def readinto(self, buffer):
        data = self.handle.read(len(buffer))
        buffer[: len(data)] = data
        return len(data)


def slim_stream(fileobj, environment: str, model: str, case: str) -> dict:
    """Slim an indent=2 JSON trace line by line, never holding the whole file.

    Top-level keys sit at two spaces of indentation and step objects at four,
    so the trace can be cut into steps without a streaming JSON library. JSON
    strings never contain raw newlines, so line boundaries are safe.
    """
    reader = io.TextIOWrapper(io.BufferedReader(_Raw(fileobj), 1 << 20), encoding="utf-8")
    first = reader.readline()
    if first.strip() != "{":
        raise ValueError("not an indented JSON object")
    top: dict = {}
    steps: list = []
    key, buffer, keep = None, [], False
    in_steps, step_lines = False, None

    def close_key():
        if key and keep and buffer:
            text = "".join(buffer).rstrip().rstrip(",")
            top.update(json.loads("{" + text + "}"))

    for line in reader:
        if in_steps:
            if step_lines is None:
                if line.startswith("    {"):
                    step_lines = [line]
                elif line.startswith("  ]"):
                    in_steps = False
                    key = None
                continue
            if line.startswith("    }"):
                step_lines.append("}")
                steps.append(slim_step(json.loads("".join(step_lines)), environment))
                step_lines = None
            else:
                step_lines.append(line)
            continue
        if line.startswith('  "'):
            close_key()
            name = json.loads(line.split('":', 1)[0].strip() + '"')
            buffer = []
            if name == "steps":
                key, keep, in_steps = name, False, True
                if line.rstrip().endswith("[]") or line.rstrip().endswith("[],"):
                    in_steps = False
                continue
            key, keep = name, name in TOP_KEYS
            if keep:
                buffer.append(line)
            continue
        if line.startswith("}"):
            break
        if keep:
            buffer.append(line)
    close_key()
    return finish(top, steps, environment, model, case)


def wanted(rel: str, models: set[str]) -> tuple[str, str] | None:
    """Map a path relative to the env root to (model, case) if it is a seed-0 paper trace."""
    parts = rel.split("/")
    if parts[-1].startswith("._"):  # macOS AppleDouble metadata, not a trace
        return None
    if not parts[-1].endswith(f"_seed{SEED}.json"):
        return None
    case = parts[-1][: -len(".json")]
    if len(parts) == 2 and parts[0] in models:
        return parts[0], case
    if len(parts) == 3 and parts[0] == "bounds" and parts[1] in BOUNDS and parts[1] in models:
        return parts[1], case
    return None


def write(trace: dict, environment: str, model: str, case: str) -> Path:
    path = DATA / "trajs" / environment / model / f"{case}.json.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(trace, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with path.open("wb") as handle, gzip.GzipFile(fileobj=handle, mode="wb", mtime=0, compresslevel=9) as gz:
        gz.write(raw)
    return path


def slim_directory(environment: str, source: Path, models: set[str]) -> int:
    count = 0
    for path in sorted(source.rglob(f"*_seed{SEED}.json")):
        hit = wanted(path.relative_to(source).as_posix(), models)
        if not hit:
            continue
        model, case = hit
        with path.open("rb") as handle:
            try:
                trace = slim_stream(handle, environment, model, case)
            except ValueError:
                trace = slim_loaded(json.loads(path.read_text()), environment, model, case)
        out = write(trace, environment, model, case)
        count += 1
        print(f"  {environment}/{model}/{case}: {path.stat().st_size / 1e6:.1f} MB -> "
              f"{out.stat().st_size / 1e6:.2f} MB", flush=True)
    return count


def slim_archive(environment: str, archive: Path, models: set[str]) -> int:
    count = 0
    proc = subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE)
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                parts = member.name.split("/", 1)
                if len(parts) != 2 or parts[0] != environment:
                    continue
                hit = wanted(parts[1], models)
                if not hit:
                    continue
                model, case = hit
                handle = tar.extractfile(member)
                trace = slim_stream(handle, environment, model, case)
                out = write(trace, environment, model, case)
                count += 1
                print(f"  {environment}/{model}/{case}: {member.size / 1e6:.1f} MB -> "
                      f"{out.stat().st_size / 1e6:.2f} MB", flush=True)
    finally:
        proc.stdout.close()
        proc.wait()
    return count


def build_manifest() -> dict:
    models = roster()
    records = []
    for path in sorted((DATA / "trajs").rglob("*.json.gz")):
        trace = json.loads(gzip.decompress(path.read_bytes()))
        meta = trace.get("metadata") or {}
        site = trace.get("website") or {}
        records.append({
            "environment": site.get("environment") or path.parts[-3],
            "model": site.get("model") or path.parent.name,
            "case": site.get("case") or path.name.removesuffix(".json.gz"),
            "path": "../" + path.relative_to(DATA).as_posix(),
            "steps": len(trace.get("steps") or []),
            "utility": trace.get("final_utility"),
            "seed": meta.get("seed", SEED),
            "agent_model": meta.get("agent_model"),
            "dynamics_model": meta.get("dynamics_model"),
        })
    records.sort(key=lambda r: (r["environment"], r["model"], r["case"]))
    return {"schema_version": 1, "models": models, "trajectories": records}


def cmd_slim(args) -> None:
    models = set(roster()) | set(BOUNDS)
    if args.models:
        models &= set(args.models.split(","))
    for spec in args.source:
        environment, _, raw = spec.partition("=")
        source = Path(raw).expanduser()
        if not environment or not source.exists():
            raise SystemExit(f"bad --source {spec!r}: expected ENV=PATH to an existing directory or archive")
        target = DATA / "trajs" / environment
        if target.exists() and not args.models:
            shutil.rmtree(target)
        print(f"{environment}: slimming from {'archive' if source.is_file() else 'directory'}", flush=True)
        n = slim_archive(environment, source, models) if source.is_file() else slim_directory(environment, source, models)
        print(f"{environment}: {n} trajectories", flush=True)
    cmd_manifest(args)


def cmd_manifest(args) -> None:
    manifest = build_manifest()
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"manifest: {len(manifest['trajectories'])} trajectories", flush=True)


def cmd_assemble(args) -> None:
    if not (DATA / "manifest.json").exists():
        raise SystemExit(f"{DATA.relative_to(ROOT)}/manifest.json is missing; run the slim stage first")
    out = Path(args.out).resolve() if args.out else BUILD
    if out.exists():
        shutil.rmtree(out)
    viewer = out / "trajectory_visualizations"
    viewer.mkdir(parents=True)
    for name in VIEWER_FILES:
        shutil.copy2(HERE / name, viewer / name)
    shutil.copy2(DATA / "manifest.json", viewer / "manifest.json")
    shutil.copytree(DATA / "trajs", out / "trajs")
    (out / ".nojekyll").write_text("")
    if (WEBSITE / "index.html").exists():
        # The project page sits at the root and links to the viewer.
        for item in WEBSITE.iterdir():
            if item.name in {"trajectory_visualizations", "trajs"}:
                raise SystemExit(f"website/{item.name} would overwrite the viewer; rename it")
            if item.is_dir():
                shutil.copytree(item, out / item.name)
            else:
                shutil.copy2(item, out / item.name)
    else:
        (out / "index.html").write_text(
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n'
            '<meta http-equiv="refresh" content="0; url=trajectory_visualizations/index.html">\n'
            '<title>FuzzyDecisionBench trajectories</title></head>\n'
            '<body><a href="trajectory_visualizations/index.html">FuzzyDecisionBench trajectories</a></body></html>\n')
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"site: {out} ({total / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    slim = sub.add_parser("slim", help="slim full traces into site_data/")
    slim.add_argument("--source", action="append", required=True, metavar="ENV=PATH")
    slim.add_argument("--models", help="comma-separated subset of models.yaml dirs and bound names "
                      "(keeps existing output for the others; lets several slims run in parallel)")
    slim.set_defaults(func=cmd_slim)
    sub.add_parser("manifest", help="rebuild site_data/manifest.json").set_defaults(func=cmd_manifest)
    assemble = sub.add_parser("assemble", help="assemble the static site into site_build/")
    assemble.add_argument("--out", help="output directory (default: trajectory_visualizations/site_build)")
    assemble.set_defaults(func=cmd_assemble)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
