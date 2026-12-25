"""Download the MIT-BIH Arrhythmia Database (about 100 MB) and check every file.

Source: https://physionet.org/content/mitdb/1.0.0/ (Open Data Commons Attribution License)
"""
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet-open.s3.amazonaws.com/mitdb/1.0.0/"
FOLDER = Path(__file__).parent / "data" / "mitdb"


def get(name):
    with urllib.request.urlopen(BASE + name, timeout=60) as reply:
        return reply.read()


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    records = get("RECORDS").decode().split()
    lines = get("SHA256SUMS.txt").decode().splitlines()
    expected = {name: digest for digest, name in (line.split(maxsplit=1) for line in lines if line)}
    names = [f"{r}.{ext}" for r in records for ext in ("hea", "dat", "atr")]

    def fetch(name):
        path = FOLDER / name
        content = path.read_bytes() if path.exists() else b""
        if hashlib.sha256(content).hexdigest() != expected[name]:
            content = get(name)
            if hashlib.sha256(content).hexdigest() != expected[name]:
                raise ValueError(f"{name}: checksum does not match")
            path.write_bytes(content)
        return len(content)

    with ThreadPoolExecutor(6) as pool:
        total = sum(pool.map(fetch, names))
    print(f"{len(names)} files, {total / 1e6:.1f} MB, all checksums match")


if __name__ == "__main__":
    sys.exit(main())
