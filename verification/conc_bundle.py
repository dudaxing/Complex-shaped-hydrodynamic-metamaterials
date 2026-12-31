"""Construct an isolated Colab/desktop source tree from the immutable Git archive."""
import argparse
import hashlib
import io
from pathlib import Path
import subprocess
import zipfile

from .conc_inputs import ARCHIVE, DATA, ROOT, KEYS, case


def build(dest):
    if dest.exists() and any(dest.iterdir()):
        raise FileExistsError(f"Use an empty destination: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    for d, v in KEYS:
        case(d, v)
    raw = subprocess.check_output(
        ["git", "archive", "--format=zip", ARCHIVE, "verification/*.py", "reproduction/*.py"],
        cwd=ROOT)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        z.extractall(dest)
    for name in ["conc_inputs.py", "conc_solve.py", "conc_batch.py", "data/conc3d/inputs.npz"]:
        target = dest/"verification"/name
        target.parent.mkdir(parents=True, exist_ok=True)
        data = (DATA.parent/name).read_bytes()
        if name.endswith(".py"):
            data = data.replace(b"\r\n", b"\n")
        target.write_bytes(data)
        print(name, hashlib.sha256(data).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    build(parser.parse_args().destination.resolve())
