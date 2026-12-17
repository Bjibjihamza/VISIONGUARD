"""Download and verify the model files listed in scripts/models.json.

    python scripts/download_models.py              # required models (detector + CNN-CTC reader)
    python scripts/download_models.py --all        # also the optional YOLOv3 character reader
    python scripts/download_models.py --check      # only verify files already in weights/
    python scripts/download_models.py --from-dir D # copy from a local folder laid out like weights/

YOLOv3 files are read directly from the MLPDR v1.0.0-beta release archive with HTTP range
requests: only the needed entries are transferred, not the whole 683 MB archive.
The CNN-CTC reader is downloaded from this repository's release. Every file is checked
against its size and SHA-256 before it is kept. Standard library only.
"""
import argparse
import hashlib
import json
import shutil
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = json.loads((Path(__file__).resolve().parent / "models.json").read_text(encoding="utf-8"))
CHUNK = 1 << 20
HEADERS = {"User-Agent": "visionguard-model-downloader"}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def is_valid(path, model):
    return path.is_file() and path.stat().st_size == model["size"] and sha256(path) == model["sha256"]


def http(url, start=None, end=None):
    headers = dict(HEADERS)
    if start is not None:
        headers["Range"] = "bytes={}-{}".format(start, "" if end is None else end)
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def progress(done, total):
    sys.stdout.write("\r  {:6.1f} / {:6.1f} MiB".format(done / 2 ** 20, total / 2 ** 20))
    sys.stdout.flush()


class RemoteZip:
    """Minimal reader for the central directory of a remote ZIP archive (HTTP range requests)."""

    def __init__(self, url):
        with http(url, 0, 0) as r:  # follows redirects; Content-Range gives the archive size
            self.url = r.geturl()
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        tail_start = max(0, self.size - 65536 - 22)
        with http(self.url, tail_start) as r:
            tail = r.read()
        pos = tail.rfind(b"PK\x05\x06")
        if pos < 0:
            raise RuntimeError("ZIP end of central directory not found")
        cd_size, cd_offset = struct.unpack("<II", tail[pos + 12:pos + 20])
        if cd_offset == 0xFFFFFFFF:
            loc = tail.rfind(b"PK\x06\x07")
            (z64_offset,) = struct.unpack("<Q", tail[loc + 8:loc + 16])
            with http(self.url, z64_offset, z64_offset + 55) as r:
                z64 = r.read()
            cd_size, cd_offset = struct.unpack("<QQ", z64[40:56])
        with http(self.url, cd_offset, cd_offset + cd_size - 1) as r:
            self.directory = r.read()

    def entry(self, name):
        data, i = self.directory, 0
        while i < len(data) and data[i:i + 4] == b"PK\x01\x02":
            method, = struct.unpack("<H", data[i + 10:i + 12])
            csize, usize = struct.unpack("<II", data[i + 20:i + 28])
            nlen, elen, clen = struct.unpack("<HHH", data[i + 28:i + 34])
            offset, = struct.unpack("<I", data[i + 42:i + 46])
            fname = data[i + 46:i + 46 + nlen].decode("utf-8", "replace")
            if fname == name:
                return method, csize, usize, offset
            i += 46 + nlen + elen + clen
        raise KeyError(name)

    def extract(self, name, dest):
        method, csize, usize, offset = self.entry(name)
        with http(self.url, offset, offset + 29) as r:
            local = r.read()
        nlen, elen = struct.unpack("<HH", local[26:30])
        start = offset + 30 + nlen + elen
        inflater = zlib.decompressobj(-15) if method == 8 else None
        if method not in (0, 8):
            raise RuntimeError("Unsupported compression method {}".format(method))
        done = 0
        with http(self.url, start, start + csize - 1) as r, dest.open("wb") as out:
            for block in iter(lambda: r.read(CHUNK), b""):
                out.write(inflater.decompress(block) if inflater else block)
                done += len(block)
                progress(done, csize)
            if inflater:
                out.write(inflater.flush())
        print()


def download(url, dest, total):
    done = 0
    with http(url) as r, dest.open("wb") as out:
        for block in iter(lambda: r.read(CHUNK), b""):
            out.write(block)
            done += len(block)
            progress(done, total)
    print()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--all", action="store_true", help="include optional models")
    parser.add_argument("--check", action="store_true", help="verify only, download nothing")
    parser.add_argument("--from-dir", type=Path, help="copy files from a local weights/ folder")
    parser.add_argument("--release-base", default=MANIFEST["release_base"], help="override the release URL")
    args = parser.parse_args()

    models = [m for m in MANIFEST["models"] if m["required"] or args.all]
    upstream = None
    failures = 0
    for model in models:
        dest = ROOT / model["path"]
        if is_valid(dest, model):
            print("OK       {}".format(model["path"]))
            continue
        if args.check:
            print("MISSING  {}".format(model["path"]) if not dest.exists() else "INVALID  {}".format(model["path"]))
            failures += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        print("GET      {}".format(model["path"]))
        try:
            if args.from_dir:
                shutil.copyfile(args.from_dir / Path(model["path"]).relative_to("weights"), tmp)
            elif model["source"] == "upstream":
                upstream = upstream or RemoteZip(MANIFEST["upstream_zip"])
                upstream.extract(model["entry"], tmp)
            else:
                download(args.release_base + model["asset"], tmp, model["size"])
        except Exception as exc:  # report and continue with the other files
            print("  failed: {}".format(exc))
            tmp.unlink(missing_ok=True)
            failures += 1
            continue
        if is_valid(tmp, model):
            tmp.replace(dest)
            print("OK       {}".format(model["path"]))
        else:
            tmp.unlink()
            print("  checksum mismatch, file discarded")
            failures += 1
    if failures:
        print("\n{} file(s) missing or invalid.".format(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
