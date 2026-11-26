"""Verify the preregistration and the archived research snapshot using only Python."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        checksum, name = line.split("  ", 1)
        if name in entries:
            raise ValueError(f"Duplicate manifest entry: {name}")
        entries[name] = checksum
    return entries


def check(archive, directory):
    for name, expected in manifest(directory / "SHA256SUMS").items():
        if digest((directory / name).read_bytes()) != expected:
            raise ValueError(f"Changed protocol file: {name}")
    config = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    if digest(archive.read_bytes()) != config["core_archive_sha256"]:
        raise ValueError("Core archive checksum mismatch")
    files = manifest(directory / "CORE_SHA256SUMS")
    with ZipFile(archive) as source:
        names = source.namelist()
        if len(names) != len(files) or set(names) != set(files):
            raise ValueError("Core archive file list mismatch")
        for name, expected in files.items():
            if digest(source.read(name)) != expected:
                raise ValueError(f"Changed core member: {name}")
    print(f"{config['validation_id']}: SHA-256 OK, {len(files)} core files")


if __name__ == "__main__":
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path,
                        default=directory / "Project_cluster_structure_12.zip")
    check(parser.parse_args().archive, directory)
