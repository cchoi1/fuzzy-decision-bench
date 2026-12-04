"""Index trajectory JSON and serve the viewer.

    fuzzy-bench viz                         # traces/, then a local URL
    fuzzy-bench viz traces/startup          # one run directory
    fuzzy-bench viz traces/smoke/run.json   # one file

The viewer is trajectory_visualizations/. This command writes its manifest and
serves the repository so the page can load the trajectory files. It does not
copy those files.
"""
from __future__ import annotations

import argparse
import functools
import json
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote

import yaml

ROOT = Path(__file__).resolve().parents[2]
VIEWER = ROOT / "trajectory_visualizations"
MANIFEST = VIEWER / "manifest.json"
SKIP_NAMES = {"SOURCES.json", "manifest.json", "run.json"}


def _source(raw: str) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path.resolve()
    from_repo = (ROOT / path).resolve()
    if from_repo.exists():
        return from_repo
    from_cwd = (Path.cwd() / path).resolve()
    return from_cwd if from_cwd.exists() else from_repo


def _inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(ROOT.resolve())
    except ValueError:
        return False
    return True


def _model_order() -> list[str]:
    path = ROOT / "models.yaml"
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text()) or {}
    order = []
    for key in ("models", "opt_in_models"):
        for model in data.get(key) or []:
            directory = model.get("dir") if isinstance(model, dict) else None
            if directory:
                order.append(str(directory))
    return order


def _identity(path: Path, metadata: dict) -> tuple[str, str, str]:
    parts = path.resolve().relative_to(ROOT.resolve()).parts
    if len(parts) >= 5 and parts[0] in {"trajs", "traces"} and parts[2] == "bounds":
        return parts[1], parts[3], path.stem
    if len(parts) >= 4 and parts[0] in {"trajs", "traces"}:
        return parts[1], parts[2], path.stem
    environment = str(metadata.get("env") or path.parent.name)
    model = str(metadata.get("agent_model") or metadata.get("agent") or "run")
    return environment, model, path.stem


def _load(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError:
        print(f"skipping {path.relative_to(ROOT)}: not valid JSON", file=sys.stderr)
        return None
    if not isinstance(data, dict) or not isinstance(data.get("steps"), list):
        return None
    return data


def _summarize(path: Path) -> dict | None:
    trace = _load(path)
    if trace is None:
        return None
    metadata = trace.get("metadata") or {}
    environment, model, case = _identity(path, metadata)
    relative = path.resolve().relative_to(ROOT.resolve()).as_posix()
    return {
        "environment": environment,
        "model": model,
        "case": case,
        "path": f"../{relative}",
        "steps": len(trace["steps"]),
        "utility": trace.get("final_utility"),
        "seed": metadata.get("seed"),
        "agent_model": metadata.get("agent_model"),
        "dynamics_model": metadata.get("dynamics_model"),
    }


def _files(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    return sorted(path for path in source.rglob("*.json") if path.name not in SKIP_NAMES)


def build_manifest(source: Path) -> dict:
    if source.is_file():
        record = _summarize(source)
        if record is None:
            raise SystemExit(f"{source} is not a trajectory (expected JSON with a steps list)")
        records = [record]
    else:
        records = [record for path in _files(source) if (record := _summarize(path))]
        records.sort(key=lambda item: (item["environment"], item["model"], item["case"]))
    return {"schema_version": 1, "models": _model_order(), "trajectories": records}


def _viewer_url(port: int, manifest: dict) -> str:
    base = f"http://127.0.0.1:{port}/trajectory_visualizations/"
    rows = manifest["trajectories"]
    if len(rows) != 1:
        return base
    return base + "viewer.html?trace=" + quote(rows[0]["path"], safe="")


class _Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return


def serve(port: int, url: str) -> None:
    handler = functools.partial(_Handler, directory=str(ROOT))
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    except OSError as exc:
        raise SystemExit(f"could not listen on 127.0.0.1:{port} ({exc})") from exc
    print(url, flush=True)
    print("Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="fuzzy-bench viz",
        description="Index trajectory JSON and serve the viewer.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "path", nargs="?", default="traces",
        help="trajectory JSON file or directory (default: traces/)",
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-serve", action="store_true", help="write the manifest and exit")
    args = parser.parse_args()

    if not VIEWER.is_dir():
        raise SystemExit(f"{VIEWER} is missing; run this from the fuzzy-bench repository")
    source = _source(args.path)
    if not _inside_repo(source):
        raise SystemExit(f"{source} is outside the repository, so the viewer cannot load it")
    if not source.exists():
        raise SystemExit(
            f"{source} does not exist. Pass a trajectory file or a traces/ directory from a local run."
        )

    manifest = build_manifest(source)
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    count = len(manifest["trajectories"])
    located = source.relative_to(ROOT) if _inside_repo(source) else source
    print(f"Indexed {count} {'trajectory' if count == 1 else 'trajectories'} from {located}", flush=True)
    if args.no_serve:
        print(MANIFEST.relative_to(ROOT), flush=True)
        return
    serve(args.port, _viewer_url(args.port, manifest))


if __name__ == "__main__":
    main()
