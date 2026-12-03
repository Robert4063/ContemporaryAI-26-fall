"""Download the standard CIFAR-10 archive and verify its official checksum."""

import argparse
import hashlib
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parent

SOURCES = {
    "official": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "zenodo": "https://zenodo.org/records/10089977/files/cifar-10-python.tar.gz?download=1",
}
EXPECTED_MD5 = "c58f30108f718f92721af3b95e74349a"


def checksum(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=SOURCES, default="official")
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = p.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    target = args.data_dir / "cifar-10-python.tar.gz"
    if not target.exists() or checksum(target) != EXPECTED_MD5:
        partial = target.with_name(target.name + ".partial")
        print(f"Downloading {SOURCES[args.source]}", flush=True)
        request = urllib.request.Request(SOURCES[args.source], headers={"User-Agent": "CIFAR10-course-experiment/1.0"})
        with urllib.request.urlopen(request, timeout=30) as response, partial.open("wb") as stream:
            megabytes = 0
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                stream.write(chunk)
                megabytes += 1
                if megabytes % 16 == 0:
                    print(f"Downloaded about {megabytes} MiB", flush=True)
        if checksum(partial) != EXPECTED_MD5:
            raise ValueError(f"Archive MD5 differs from official CIFAR-10 checksum: {partial}")
        partial.replace(target)
    print(f"Verified official MD5: {EXPECTED_MD5}", flush=True)
    # Torchvision checks individual batch hashes after extracting the archive.
    from torchvision.datasets import CIFAR10
    dataset = CIFAR10(str(args.data_dir), train=True, download=True)
    print(f"Ready: {len(dataset)} official training images at {args.data_dir}", flush=True)


if __name__ == "__main__":
    main()
