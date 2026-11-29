"""Hash omitted cloud sources and compare them with local candidate copies.

Only paths, sizes and SHA256 values are returned; file contents are never exported.
"""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess


OLD_PREFIX = "analysis/delivery_source_return_20261129"
NEW_PREFIX = "analysis/delivery_skipped_check_20261129"
RETURN_REF = "refs/remotes/origin/codex/delivery-skipped-hashes-20261129"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() == raw:
            return
        raise RuntimeError(f"Refusing to replace an existing different file: {path}")
    with path.open("xb") as handle:
        handle.write(raw)


def cloud(manifest, parent):
    old_parent = Path(manifest["parent"])
    parent = parent.resolve()
    records = []
    for item in manifest["skipped"]:
        source = item["source"]
        original = Path(source)
        if not original.is_absolute() or not original.is_relative_to(old_parent):
            raise RuntimeError("Manifest contains a source outside its parent")
        relative = original.relative_to(old_parent)
        if ".." in relative.parts:
            raise RuntimeError("Unsafe source path")
        path = parent / relative
        row = {"source": source}
        if path.is_symlink() or not path.resolve().is_relative_to(parent):
            row["status"] = "unsafe_path"
        elif not path.is_file():
            row["status"] = "missing"
        else:
            try:
                before = path.stat()
                checksum = digest(path)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    row["status"] = "changed_during_read"
                else:
                    row.update(status="ok", bytes=after.st_size, sha256=checksum)
            except OSError as error:
                row.update(status="read_error", error_type=type(error).__name__)
        records.append(row)
    return {"schema": "delivery-skipped-fingerprints-v1", "records": records}


def compare(manifest, fingerprints, repo):
    if fingerprints.get("schema") != "delivery-skipped-fingerprints-v1":
        raise RuntimeError("Unexpected fingerprint schema")
    records = fingerprints["records"]
    expected = [row["source"] for row in manifest["skipped"]]
    if len(expected) != len(set(expected)):
        raise RuntimeError("Duplicate sources in original manifest")
    if len(records) != len(expected) or {r["source"] for r in records} != set(expected):
        raise RuntimeError("Fingerprint source list differs from original manifest")
    projects = sorted(manifest["projects"], key=lambda p: len(p["path"]), reverse=True)
    rows = []
    for record in records:
        source = record["source"]
        project = next((p for p in projects if source.startswith(p["path"] + "/")), None)
        if project is None:
            raise RuntimeError("Source has no known project mapping")
        relative = source[len(project["path"]) + 1:]
        parts = relative.split("/")
        if ".." in parts or "\\" in relative or ":" in relative:
            raise RuntimeError("Unsafe local candidate path")
        candidates = [repo / relative, repo / "upstream/shopping-grpo-longhorizon" / relative]
        checked = []
        for path in candidates:
            if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(repo):
                checked.append({"path": str(path.relative_to(repo)), "sha256": digest(path)})
        matches = [p["path"] for p in checked if p["sha256"] == record.get("sha256")]
        if record["status"] != "ok":
            status = "cloud_unavailable"
        elif matches:
            status = "local_exact_match"
        elif checked:
            status = "content_differs_needs_return"
        else:
            status = "no_local_candidate_needs_return"
        rows.append({**record, "project": project["archive_prefix"], "relative": relative,
                     "comparison": status, "local_candidates": checked, "exact_matches": matches})
    counts = {key: sum(r["comparison"] == key for r in rows) for key in (
        "local_exact_match", "content_differs_needs_return",
        "no_local_candidate_needs_return", "cloud_unavailable")}
    return {"schema": "delivery-skipped-comparison-v1", "counts": counts, "records": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    cloud_parser = commands.add_parser("cloud")
    cloud_parser.add_argument("--parent", type=Path, required=True)
    cloud_parser.add_argument("--manifest", type=Path,
                              default=Path(__file__).resolve().parents[1] / OLD_PREFIX / "manifest.json")
    cloud_parser.add_argument("--output-dir", type=Path, required=True)
    local_parser = commands.add_parser("receive")
    local_parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    local_parser.add_argument("--ref", default=RETURN_REF)
    local_parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.mode == "cloud":
        result = cloud(read_json(args.manifest), args.parent)
        save_json(args.output_dir / "skipped_fingerprints.json", result)
        print(json.dumps({"records": len(result["records"]), "read_ok": sum(
            r["status"] == "ok" for r in result["records"]), "output": str(args.output_dir)}, indent=2))
    else:
        repo = args.repo.resolve()
        commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "--verify",
                                          args.ref + "^{commit}"]).decode("ascii").strip()
        raw = subprocess.check_output(["git", "-C", str(repo), "show",
                                       f"{commit}:{NEW_PREFIX}/skipped_fingerprints.json"])
        fingerprints = json.loads(raw)
        result = compare(read_json(repo / OLD_PREFIX / "manifest.json"), fingerprints, repo)
        result["return_commit"] = commit
        destination = args.output_dir or repo / NEW_PREFIX
        save_json(destination / "skipped_fingerprints.json", fingerprints)
        save_json(destination / "comparison.json", result)
        print(json.dumps({"destination": str(destination), **result["counts"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
