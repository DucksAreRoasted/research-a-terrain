"""Archive or restore a numbered restart snapshot using a dedicated local bare Git repo.

Push/fetch the emitted reference using the usual Git transport. Publication
and restoration are atomic. The original checkpoint is never removed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import tempfile
import zlib

CHUNK = 16 * 1024 * 1024


def git(repo, *args, data=None):
    return sp.run(
        ["git", "--git-dir", str(repo), *args], input=data, stdout=sp.PIPE, check=True
    ).stdout


def file_digest(stream):
    digest = hashlib.sha256()
    total = 0
    while data := stream.read(CHUNK):
        digest.update(data)
        total += len(data)
    return total, digest.hexdigest()


def archive(repo, source, *, zstd=False):
    name = source.name
    if not re.fullmatch(r"models_[1-9][0-9]*\.pt", name):
        raise ValueError("Expected a numbered checkpoint")
    if not repo.exists():
        sp.run(["git", "init", "-q", "--bare", str(repo)], check=True)
    if git(repo, "rev-parse", "--is-bare-repository").strip() != b"true":
        raise ValueError("Use a dedicated bare repo")
    # The payload is already compressed. Searching for binary deltas
    # between them slows the first push and uses substantial server memory.
    git(repo, "config", "pack.window", "0")
    git(repo, "config", "core.compression", "0")
    chunks = []
    tree = []

    def blob(path, data):
        oid = git(repo, "hash-object", "-w", "--stdin", data=data).decode().strip()
        tree.append(f"100644 blob {oid}\t{path}\n")

    def part(data):
        name = f"part-{len(chunks):05d}"
        blob(name, data)
        chunks.append(name)

    with source.open("rb") as f:
        if zstd:
            # Consecutive state and control tensors occur hundreds of MiB apart
            # in the Torch archive. Let one stream match across all Git chunks.
            total, sha = file_digest(f)
            f.seek(0)
            with sp.Popen(
                ["zstd", "-q", "-c", "-3", "-T2", "--long=30"], stdin=f, stdout=sp.PIPE
            ) as proc:
                with proc.stdout as encoded:
                    while data := encoded.read(CHUNK):
                        part(data)
                if proc.wait():
                    raise RuntimeError("Checkpoint compression failed")
        else:
            digest = hashlib.sha256()
            total = 0
            while data := f.read(CHUNK):
                part(zlib.compress(data, 1))
                digest.update(data)
                total += len(data)
            sha = digest.hexdigest()
    manifest = dict(
        version=2 if zstd else 1, filename=name, bytes=total, sha256=sha, parts=chunks
    )
    blob("manifest.json", json.dumps(manifest, sort_keys=True).encode())
    oid = git(repo, "mktree", data="".join(tree).encode()).decode().strip()
    # A tree ref is enough and does not require identity, a worktree, or history.
    ref = f"refs/checkpoints/{source.stem}-{sha[:16]}" + ("-zstd" if zstd else "")
    git(repo, "update-ref", ref, oid)
    return dict(ref=ref, tree=oid, bytes=total, sha256=sha)


def restore(repo, ref, destination):
    tree = (
        git(repo, "rev-parse", "--verify", "--end-of-options", ref + "^{tree}")
        .decode()
        .strip()
    )
    manifest = json.loads(git(repo, "show", tree + ":manifest.json"))
    if manifest["version"] not in (1, 2) or destination.exists():
        raise ValueError("Unknown format or output already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=destination.parent, delete=False)
    try:

        def parts():
            for i, part in enumerate(manifest["parts"]):
                if part != f"part-{i:05d}":
                    raise ValueError("Invalid chunk")
                yield git(repo, "show", tree + ":" + part)

        with f:
            if manifest["version"] == 2:
                with sp.Popen(
                    ["zstd", "-q", "-d", "-c", "--long=30"], stdin=sp.PIPE, stdout=f
                ) as proc:
                    with proc.stdin as encoded:
                        for data in parts():
                            encoded.write(data)
                    if proc.wait():
                        raise ValueError("Invalid compressed checkpoint")
            else:
                for data in parts():
                    f.write(zlib.decompress(data))
            f.seek(0)
            size, sha = file_digest(f)
            if size != manifest["bytes"] or sha != manifest["sha256"]:
                raise ValueError("Incomplete or damaged checkpoint")
            f.flush()
            os.fsync(f.fileno())
        os.link(f.name, destination)
    finally:
        Path(f.name).unlink(missing_ok=True)
    return dict(bytes=size, sha256=sha)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="action", required=True)
    a = sub.add_parser("archive")
    a.add_argument("repo", type=Path)
    a.add_argument("file", type=Path)
    a.add_argument(
        "--zstd",
        action="store_true",
        help="Match repeated tensors with a 1 GiB compression window",
    )
    r = sub.add_parser("restore")
    r.add_argument("repo", type=Path)
    r.add_argument("ref")
    r.add_argument("output", type=Path)
    args = p.parse_args()
    result = (
        archive(args.repo, args.file, zstd=args.zstd)
        if args.action == "archive"
        else restore(args.repo, args.ref, args.output)
    )
    print(json.dumps(result))
