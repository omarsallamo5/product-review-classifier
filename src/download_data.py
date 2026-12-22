"""Download the Amazon Fine Food Reviews dataset (no authentication required).

Source: https://snap.stanford.edu/data/web-FineFoods.html
File  : finefoods.txt.gz  (568,454 reviews, ~116 MB compressed)

Usage: python -m src.download_data
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request

from src import config
from src.utils import get_logger

log = get_logger("download_data")


def sha256(path, chunk=1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def main(url: str = config.DATA_URL) -> None:
    if config.RAW_FILE.exists():
        log.info("already downloaded: %s (%s)", config.RAW_FILE, sha256(config.RAW_FILE)[:16])
        return
    log.info("downloading %s", url)

    def progress(blocks, block_size, total):
        if total > 0 and blocks % 200 == 0:
            pct = min(100, blocks * block_size * 100 / total)
            sys.stdout.write(f"\r{pct:5.1f}%")
            sys.stdout.flush()

    urllib.request.urlretrieve(url, config.RAW_FILE, reporthook=progress)
    print()
    log.info("saved %s (sha256=%s)", config.RAW_FILE, sha256(config.RAW_FILE))


if __name__ == "__main__":
    main()
