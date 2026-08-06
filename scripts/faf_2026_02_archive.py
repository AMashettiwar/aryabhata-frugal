"""Build the updated repository archive for FAF-2026-02.

Produces a self-contained snapshot that survives this environment being
reclaimed: a git bundle carrying the full history, a file manifest with
SHA-256 hashes, and the study's result artifacts.

The bundle is taken from the committed tree, not the working directory, so the
archive cannot contain uncommitted state that no commit describes. If the
working tree is dirty the script says so and records it rather than silently
archiving a mixture.

``archive/FAF-2026-01/`` is **not** touched. It is a separate, immutable
archive of a closed study, and this script neither reads into it for content
nor writes anything under it.

Run: ``PYTHONPATH=. python3 scripts/faf_2026_02_archive.py``
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from foundry.provenance.hashing import hash_file, hash_json

OUT = Path("archive/FAF-2026-02")
# Artifact trees worth carrying beside the bundle. Checkpoints are excluded:
# they are large, and their hashes are already inside the run records.
ARTIFACT_DIRS = ["results/FAF-2026-02", "exploratory/FAF-2026-02",
                 "docs/FAF-2026-02"]
SKIP_SUFFIXES = (".pt",)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "git").mkdir(exist_ok=True)

    dirty = _git("status", "--porcelain")
    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")

    bundle = OUT / "git" / "repo.bundle"
    subprocess.run(["git", "bundle", "create", str(bundle), "--all"],
                   check=True, capture_output=True)
    verify = subprocess.run(["git", "bundle", "verify", str(bundle)],
                            capture_output=True, text=True)

    files: list[dict[str, Any]] = []
    for d in ARTIFACT_DIRS:
        root = Path(d)
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and not p.name.endswith(SKIP_SUFFIXES):
                files.append({"path": str(p), "sha256": hash_file(p),
                              "bytes": p.stat().st_size})

    manifest: dict[str, Any] = {
        "study_id": "FAF-2026-02",
        "classification": ("Exploratory pilot and preregistration package. No "
                           "confirmatory run has been executed."),
        "git_commit": commit,
        "git_branch": branch,
        "working_tree_clean": dirty == "",
        "uncommitted_paths": dirty.splitlines(),
        "bundle": {
            "path": str(bundle),
            "sha256": hash_file(bundle),
            "bytes": bundle.stat().st_size,
            "verify_ok": verify.returncode == 0,
            "verify_output": (verify.stdout + verify.stderr).strip().splitlines(),
            "restore": f"git clone {bundle.name} <dir> && git checkout {branch}",
        },
        "pushed_to_remote": False,
        "push_note": ("git push and the GitHub API both return HTTP 403 while "
                      "reads return 200. This bundle is the recovery path if "
                      "the environment is reclaimed before write access "
                      "exists. See results/FAF-2026-02/external_access_check.json"),
        "faf_2026_01_archive": ("archive/FAF-2026-01/ is a separate immutable "
                                "archive and was not modified by this script."),
        "artifact_files": files,
        "n_artifact_files": len(files),
        "checkpoints_excluded": ("*.pt omitted for size; their SHA-256 hashes "
                                 "are recorded inside the run records."),
    }
    manifest["manifest_sha256"] = hash_json(manifest)

    path = OUT / "MANIFEST.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"commit          {commit} ({branch})")
    print(f"tree clean      {manifest['working_tree_clean']}")
    print(f"bundle          {bundle} "
          f"({bundle.stat().st_size/1024/1024:.1f} MiB, "
          f"verify_ok={manifest['bundle']['verify_ok']})")
    print(f"artifact files  {len(files)}")
    print(f"manifest_sha256 {manifest['manifest_sha256']}")
    print(f"written to      {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
