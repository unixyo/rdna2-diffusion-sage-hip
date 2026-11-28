#!/usr/bin/env python3
"""Create/check the diffusion-v4 source and binary freeze without importing torch.

Create after the final build:
  python3 -B bench/freeze_v4.py --out results/v4_final_build/frozen_manifest.json
Check before/after measurements:
  python3 -B bench/freeze_v4.py --check results/v4_final_build/frozen_manifest.json

Only build.sh, selected src files, ABI manifests, and bench Python files are
frozen. Documentation, reports and results remain writable. Added and missing
covered files fail checks just like changed hashes. Git branch, HEAD and the
signed-off base commit are included. No GPU library is imported or executed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_BRANCH = "main"
BASE_REVISION = "c767a6b"
SCHEMA_VERSION = 1
SOURCE_SUFFIXES = (".hip", ".cpp", ".inc", ".py", ".so")
POLICY = {
    "root_file": "build.sh",
    "src_recursive_suffixes": list(SOURCE_SUFFIXES),
    "abi_manifests": "src/_cpp_cache/*/manifest.json",
    "bench_python": "bench/**/*.py",
    "excluded": ["docs", "reports", "results", "build logs", "object files", "Python bytecode"],
}


def in_root(path, *, existing=False):
    path = Path(path)
    path = (path if path.is_absolute() else ROOT / path).resolve(strict=existing)
    if not path.is_relative_to(ROOT):
        raise ValueError(f"Path must stay inside the dedicated worktree: {path}")
    return path


def covered_name(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != name:
        return False
    if name == "build.sh":
        return True
    if len(path.parts) >= 2 and path.parts[0] == "src" and path.suffix in SOURCE_SUFFIXES:
        return True
    if (len(path.parts) == 4 and path.parts[:2] == ("src", "_cpp_cache")
            and path.name == "manifest.json"):
        return True
    return len(path.parts) >= 2 and path.parts[0] == "bench" and path.suffix == ".py"


def file_sha256(path):
    # Detect a concurrent rewrite, including in-place edits preserving the inode.
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, field) != getattr(after, field) for field in fields):
        raise RuntimeError(f"File changed while hashing: {path}")
    return digest.hexdigest()


def covered_files():
    paths = {ROOT / "build.sh"} if (ROOT / "build.sh").exists() else set()
    for subtree in ("src", "bench"):
        directory = ROOT / subtree
        if not directory.is_dir():
            raise FileNotFoundError(f"Required source directory is missing: {directory}")
        for path in directory.rglob("*"):
            name = path.relative_to(ROOT).as_posix()
            if covered_name(name) and (path.is_file() or path.is_symlink()):
                paths.add(path)
    for path in paths:
        in_root(path, existing=True)
        if not path.is_file():
            raise ValueError(f"Covered path is not a regular file: {path}")
    return sorted(paths)


def git_metadata():
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    def read(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True,
                                       stderr=subprocess.PIPE, env=env).strip()
    branch = read("symbolic-ref", "--short", "HEAD")
    head = read("rev-parse", "HEAD")
    base = read("rev-parse", f"{BASE_REVISION}^{{commit}}")
    ancestor = subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", base, head],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env).returncode
    if branch != EXPECTED_BRANCH:
        raise RuntimeError(f"Expected branch {EXPECTED_BRANCH}, found {branch}")
    if ancestor != 0:
        raise RuntimeError(f"HEAD {head} does not descend from base {base}")
    return {"branch": branch, "head": head, "base_revision": BASE_REVISION,
            "base_commit": base, "head_descends_from_base": True}


def snapshot(require_complete=True):
    files = {path.relative_to(ROOT).as_posix(): file_sha256(path)
             for path in covered_files()}
    required_groups = {
        "build.sh": "build.sh" in files,
        "HIP source": any(name.startswith("src/") and name.endswith(".hip") for name in files),
        "HIP library": any(name.startswith("src/lib") and name.endswith(".so") for name in files),
        "ABI library": any(name.startswith("src/_cpp_cache/") and name.endswith(".so") for name in files),
        "ABI manifest": any(name.startswith("src/_cpp_cache/") and name.endswith("/manifest.json") for name in files),
        "benchmark Python": any(name.startswith("bench/") and name.endswith(".py") for name in files),
    }
    missing = [name for name, exists in required_groups.items() if not exists]
    if require_complete and missing:
        raise RuntimeError(f"Cannot freeze an incomplete build: missing {missing}")
    return {"git": git_metadata(), "files": files}


def check_manifest(path, expected_sha256=None):
    """Return complete failure evidence; callers decide whether to stop a run."""
    result = {"path": str(path), "sha256": None, "passed": False, "errors": [],
              "missing": [], "unexpected": [], "changed": {}, "git_changed": {}}
    try:
        path = in_root(path, existing=True)
        result["path"] = str(path)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        result["sha256"] = digest
        if expected_sha256 is not None and digest != expected_sha256:
            result["errors"].append("Frozen manifest bytes changed during the run")
            result["expected_manifest_sha256"] = expected_sha256
        manifest = json.loads(raw)
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported frozen-manifest schema")
        if manifest.get("root") != str(ROOT) or manifest.get("policy") != POLICY:
            raise ValueError("Manifest root or coverage policy differs from this worktree")
        expected = manifest.get("files")
        if not isinstance(expected, dict) or not expected:
            raise ValueError("Manifest files must be a nonempty immutable hash map")
        for name, digest in expected.items():
            if (not isinstance(name, str) or not covered_name(name)
                    or not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest)):
                raise ValueError(f"Invalid frozen-file entry: {name!r}")
        current = snapshot(require_complete=False)
        actual = current["files"]
        result["expected_file_count"] = len(expected)
        result["actual_file_count"] = len(actual)
        result["missing"] = sorted(set(expected) - set(actual))
        result["unexpected"] = sorted(set(actual) - set(expected))
        result["changed"] = {name: {"expected": expected[name], "actual": actual[name]}
                             for name in sorted(set(expected) & set(actual))
                             if expected[name] != actual[name]}
        expected_git = manifest.get("git")
        if not isinstance(expected_git, dict):
            raise ValueError("Missing frozen git identity")
        result["git_changed"] = {
            key: {"expected": expected_git.get(key), "actual": value}
            for key, value in current["git"].items() if expected_git.get(key) != value}
        result["passed"] = not any(result[key] for key in (
            "errors", "missing", "unexpected", "changed", "git_changed"))
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    return result


def create_manifest(path):
    path = in_root(path)
    if covered_name(path.relative_to(ROOT).as_posix()):
        raise ValueError("The frozen manifest cannot itself be a covered source/binary file")
    current = snapshot()
    manifest = {"schema_version": SCHEMA_VERSION, "root": str(ROOT), "policy": POLICY,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "file_count": len(current["files"]), **current}
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never replace an earlier freeze; use a fresh path for a new measurement set.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return check_manifest(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="Create a new frozen manifest; refuses overwrite")
    mode.add_argument("--check", type=Path, help="Verify an existing frozen manifest")
    args = parser.parse_args()
    try:
        result = create_manifest(args.out) if args.out else check_manifest(args.check)
    except Exception as exc:
        result = {"passed": False, "errors": [f"{type(exc).__name__}: {exc}"]}
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    if not result["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
