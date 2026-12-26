"""Copy one existing Ollama model to a new directory, verifying all blob hashes."""

import argparse
import hashlib
import json
import re
from pathlib import Path

MODEL_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
DIGEST = re.compile(r"sha256:([a-f0-9]{64})")
# SHA256 of the approved local Ollama manifest verified in the Lab 6 bundle.
APPROVED_MANIFEST_SHA256 = {
    "qwen3:1.7b": "0f45bae8cd2fec097cf09b400b078cf42388a1f5702f4058d2d6d641a09db46d",
}


def seed(source: Path, destination: Path, model: str) -> None:
    name, separator, tag = model.rpartition(":")
    if not separator or not MODEL_PART.fullmatch(name) or not MODEL_PART.fullmatch(tag):
        raise ValueError("Use an explicit library model tag, such as qwen3:1.7b")
    if model not in APPROVED_MANIFEST_SHA256:
        raise ValueError("Model tag has no approved manifest digest")
    relative = Path("manifests/registry.ollama.ai/library") / name / tag
    raw = (source / relative).read_bytes()
    if hashlib.sha256(raw).hexdigest() != APPROVED_MANIFEST_SHA256[model]:
        raise ValueError("Manifest checksum mismatch")
    manifest = json.loads(raw)
    digests = []
    for item in [manifest["config"], *manifest["layers"]]:
        match = DIGEST.fullmatch(item.get("digest", ""))
        if not match:
            raise ValueError("Invalid blob digest")
        digests.append(match.group(1))
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Destination must be empty")
    blobs = destination / "blobs"
    blobs.mkdir()
    for digest in dict.fromkeys(digests):
        filename = f"sha256-{digest}"
        checksum = hashlib.sha256()
        with (source / "blobs" / filename).open("rb") as src, (blobs / filename).open("xb") as dst:
            while chunk := src.read(1024 * 1024):
                checksum.update(chunk)
                dst.write(chunk)
        if checksum.hexdigest() != digest:
            raise ValueError("Blob checksum mismatch")
    target = destination / relative
    target.parent.mkdir(parents=True)
    with target.open("xb") as output:
        output.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--destination", required=True, type=Path)
    parser.add_argument("--model", default="qwen3:1.7b")
    args = parser.parse_args()
    seed(args.source, args.destination, args.model)
    print("Selected model copied and verified.")


if __name__ == "__main__":
    main()
