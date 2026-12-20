"""Download EVOLIN annotated sequences from the authors' public Yandex Disk folder.

The folder is linked from README.md: https://disk.yandex.com/d/DLAOGP6FI_27hQ
Sequences: lr_kt2 (430 MB), of_kt2 (303 MB), fr1_desk (345 MB), fr3_cabinet (507 MB).

Usage: python3 fetch_data.py <data dir> [sequence ...]   (default: lr_kt2 fr3_cabinet)
"""

import json
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

PUBLIC_KEY = "https://disk.yandex.com/d/DLAOGP6FI_27hQ"
API = "https://cloud-api.yandex.net/v1/disk/public/resources/download"
KNOWN = ("lr_kt2", "of_kt2", "fr1_desk", "fr3_cabinet")


def fetch(data_dir: Path, seq: str) -> None:
    if (data_dir / seq / seq / "annotations.xml").is_file():
        print(f"[fetch] {seq}: already present")
        return
    query = urllib.parse.urlencode({"public_key": PUBLIC_KEY, "path": f"/{seq}.zip"})
    with urllib.request.urlopen(f"{API}?{query}", timeout=60) as response:  # nosec B310
        href = json.load(response)["href"]
    if not href.startswith("https://"):
        raise RuntimeError(f"unexpected download URL for {seq}")
    zip_path = data_dir / f"{seq}.zip"
    print(f"[fetch] {seq}: downloading")
    with urllib.request.urlopen(href, timeout=120) as response:  # nosec B310
        with open(zip_path, "wb") as out:
            shutil.copyfileobj(response, out, length=1 << 20)
    target = (data_dir / seq).resolve()
    with zipfile.ZipFile(zip_path) as archive:
        for member in archive.namelist():
            if not (target / member).resolve().is_relative_to(target):
                raise RuntimeError(f"unsafe path in archive: {member}")
        archive.extractall(target)
    zip_path.unlink()
    print(f"[fetch] {seq}: done")


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    data_dir = Path(sys.argv[1])
    seqs = sys.argv[2:] or ["lr_kt2", "fr3_cabinet"]
    data_dir.mkdir(parents=True, exist_ok=True)
    for seq in seqs:
        if seq not in KNOWN:
            print(f"[fetch] unknown sequence {seq}; expected one of {KNOWN}")
            return 2
        fetch(data_dir, seq)
    return 0


if __name__ == "__main__":
    sys.exit(main())
