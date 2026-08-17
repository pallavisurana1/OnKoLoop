"""Mirror the Biomni data lake to `/eagle` with a sha256 manifest (HYP-30).

The compute nodes have no internet and Biomni's tool APIs are slow and rate-limited, so the
76-file lake is staged once on a shared filesystem and read from there. Biomni ships no
checksums, so this writes its OWN sha256 manifest (`SHA256SUMS`) — on an offline node a
silently-truncated file is undetectable and produces a wrong analysis with no error, so the
manifest is the difference between a trustworthy mirror and a hopeful one.

Two source modes, because the lake arrives two ways:
  * `--from-dir <path>`   copy from an existing local Biomni lake (the usual case: Biomni is
                          pip-installed and its data lake is on disk somewhere).
  * `--from-manifest <f>` fetch a list of `url  name` pairs (for a fresh stage from URLs).

Idempotent: an already-correct file (present with the right sha256) is skipped, so re-running
after a partial transfer only moves what is missing. Verify-only mode (`--verify`) re-checks a
staged mirror against its manifest without copying anything — the check you run on the node.

Stdlib + the shared `lake` helpers only, so it runs on a login node with a bare interpreter.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from ..coscientist.lake import (LakeCache, read_manifest, sha256_file, write_manifest,
                                _MANIFEST_NAME)


def mirror_from_dir(src: Path, dest: Path, *, log=print) -> tuple[int, int]:
    """Copy every file from `src` into `dest`, skipping ones already present + correct.

    Returns (copied, skipped). Idempotent via the manifest: a file whose sha256 already matches
    is not re-copied, so a resumed transfer is cheap.
    """
    dest.mkdir(parents=True, exist_ok=True)
    existing = read_manifest(dest)
    copied = skipped = 0
    for p in sorted(src.rglob("*")):
        if not p.is_file() or p.name == _MANIFEST_NAME:
            continue
        rel = p.relative_to(src)
        target = dest / rel
        if target.exists() and str(rel) in existing:
            sha, _size = existing[str(rel)]
            if sha256_file(target) == sha:
                skipped += 1
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, target)
        copied += 1
        log(f"  copied {rel}")
    return copied, skipped


def mirror_from_urls(manifest_file: Path, dest: Path, *, log=print) -> tuple[int, int]:
    """Fetch `url  name` pairs listed in `manifest_file` into `dest`. Network required here."""
    import urllib.request
    dest.mkdir(parents=True, exist_ok=True)
    copied = skipped = 0
    for line in manifest_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        url = parts[0]
        name = parts[1] if len(parts) > 1 else url.rsplit("/", 1)[-1]
        target = dest / name
        if target.exists():
            skipped += 1
            continue
        log(f"  fetching {name} <- {url}")
        urllib.request.urlretrieve(url, target)     # noqa: S310 (explicit staging step)
        copied += 1
    return copied, skipped


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="mirror the Biomni lake + write a sha256 manifest")
    ap.add_argument("--dest", required=True, help="staging dir (e.g. /eagle/.../biomni_lake)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--from-dir", help="copy from an existing local Biomni lake")
    src.add_argument("--from-manifest", help="fetch a `url name` list (needs network)")
    ap.add_argument("--verify", action="store_true",
                    help="only re-check the staged mirror against its manifest; copy nothing")
    args = ap.parse_args(argv)

    dest = Path(args.dest).expanduser()

    if args.verify:
        cache = LakeCache(dest)
        if not cache.available():
            print(f"error: {dest} is not a directory", file=sys.stderr)
            return 2
        rep = cache.verify()
        print(f"verify {dest}: {rep.summary()}")
        for r in rep.mismatched:
            print(f"  MISMATCH {r}")
        for r in rep.missing:
            print(f"  MISSING  {r}")
        return 0 if rep.clean else 1

    if args.from_dir:
        copied, skipped = mirror_from_dir(Path(args.from_dir).expanduser(), dest)
    elif args.from_manifest:
        copied, skipped = mirror_from_urls(Path(args.from_manifest).expanduser(), dest)
    else:
        print("error: pass --from-dir or --from-manifest (or --verify)", file=sys.stderr)
        return 2

    manifest = write_manifest(dest)
    cache = LakeCache(dest)
    rep = cache.verify()
    print(f"mirrored to {dest}: {copied} copied, {skipped} already present")
    print(f"manifest: {manifest} ({cache.file_count()} files)")
    print(f"verify: {rep.summary()}")
    return 0 if rep.clean else 1


if __name__ == "__main__":
    sys.exit(main())
