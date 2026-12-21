"""Resolve a committed pair inside its selected stage, even after relocation."""
from pathlib import Path
import hashlib
import json


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_pair(folder, expected_receipt=None):
    folder = Path(folder).resolve()
    contents = (folder / "committed.json").read_bytes()
    receipt_id = hashlib.sha256(contents).hexdigest()
    if expected_receipt and receipt_id != expected_receipt:
        raise ValueError("The source stage changed after launch preparation. Prepare a new run.")
    receipt = json.loads(contents)
    count = receipt["completed_updates"]
    if type(count) is not int or count < 0:
        raise ValueError("Invalid committed update count.")
    paths = []
    for field in ("checkpoint", "state"):
        recorded = Path(receipt[field])
        # The producer writes absolute <stage>/commits/<slot> paths. Loading
        # an old absolute path would silently bypass the selected local copy.
        if recorded.is_absolute():
            if recorded.parent.name != "commits":
                raise ValueError(f"Unexpected absolute {field} path in the source receipt.")
            recorded = Path("commits") / recorded.name
        path = (folder / recorded).resolve()
        if path.parent != folder / "commits" or not path.is_file():
            raise ValueError(f"Missing or misplaced {field} in {folder}")
        if digest(path) != receipt[field + "_sha256"]:
            raise ValueError(f"Checksum mismatch for {field} in {folder}")
        paths.append(path)
    if paths[0] == paths[1]:
        raise ValueError("A committed pair needs two distinct files.")
    return paths[0], paths[1], count, receipt_id


def resume_files(checkpoint, expected_receipt=None):
    checkpoint = Path(checkpoint).resolve()
    saved, visible, updates, _ = read_pair(checkpoint.parent.parent, expected_receipt)
    if saved != checkpoint:
        raise ValueError("The requested learner does not match the committed pair.")
    return visible, updates
