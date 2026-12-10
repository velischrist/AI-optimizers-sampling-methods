"""Check the published fixtures, file digests, and study-specific test splits."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def split_ids(path):
    with gzip.open(ROOT / path, "rt") as file:
        splits = json.load(file)
    ids = {name: [example["id"] for example in splits[name]]
           for name in ("proposal", "validation", "test")}
    if [len(items) for items in ids.values()] != [150, 300, 300]:
        raise ValueError(f"Unexpected split sizes in {path}")
    if len({item for items in ids.values() for item in items}) != 750:
        raise ValueError(f"Duplicate question IDs within or across splits in {path}")
    return ids


def main():
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    for entry in manifest["artifacts"]:
        data = (ROOT / entry["path"]).read_bytes()
        if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
            raise SystemExit(f'Checksum or size mismatch: {entry["path"]}')
        print("OK", entry["path"])

    local = split_ids("data/hotpot_fixture.json.gz")
    hosted = split_ids("data/hosted/hotpot_fixture.json.gz")
    if any(local[split] != hosted[split] for split in ("proposal", "validation")):
        raise SystemExit("Local and hosted proposal or validation IDs differ.")
    if set(local["test"]) & set(hosted["test"]):
        raise SystemExit("Local and hosted test sets overlap.")
    print("OK local and hosted fixtures share proposal and validation IDs and have disjoint test IDs")


if __name__ == "__main__":
    main()
