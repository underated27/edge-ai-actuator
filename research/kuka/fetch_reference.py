"""Fetch a bounded, day-spaced healthy subset using HTTP ZIP range requests.

No full-archive fallback is permitted. ZIP metadata, member CRC and MAT filenames
are checked. Source: Sheffield DOI 10.15131/shef.data.27368490.v1, November 2022.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import zipfile

URL = "https://ndownloader.figshare.com/files/50106651"
SIZE = 47559069799
PATTERN = re.compile(r"F_\d{2}_Nov_2022_\d{2}_\d{2}_\d{2}\.mat$")


class RemoteZip(io.RawIOBase):
    def __init__(self, url=URL, size=SIZE, disk_cache=None):
        self.url, self.size, self.position = url, size, 0
        self.cache = []
        self.transferred = 0
        self.disk_cache = Path(disk_cache) if disk_cache else None
        if self.disk_cache:
            self.disk_cache.mkdir(parents=True, exist_ok=True)

    def range_bytes(self, start, end):
        length = end - start + 1
        cached = self.disk_cache / f"{start}-{end}.bin" if self.disk_cache else None
        if cached and cached.exists() and cached.stat().st_size == length:
            return cached.read_bytes()
        with tempfile.TemporaryDirectory(prefix="kuka-range-") as tmp:
            body, headers = Path(tmp) / "body", Path(tmp) / "headers"
            subprocess.run(["curl", "--location", "--fail", "--silent", "--show-error",
                            "--retry", "2", "--max-time", "90", "--max-filesize", str(length),
                            "--range", f"{start}-{end}", "--dump-header", str(headers),
                            "--output", str(body), f"{self.url}?range={start}-{end}&request={time.time_ns()}"], check=True)
            payload = body.read_bytes()
            if f"content-range: bytes {start}-{end}/{self.size}" not in headers.read_text().lower() or len(payload) != length:
                raise ValueError("server did not honor the exact archive range")
        self.transferred += length
        if cached:
            with tempfile.NamedTemporaryFile(dir=cached.parent,delete=False) as temporary:
                temporary.write(payload)
                staging=Path(temporary.name)
            staging.replace(cached)
        return payload

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if position < 0:
            raise ValueError("negative archive seek")
        self.position = position
        return position

    def read(self, count=-1):
        if count < 0:
            count = self.size - self.position
            if count > 1_000_000:
                raise ValueError("unbounded archive reads are forbidden outside the ZIP tail")
        count = min(count, self.size - self.position)
        if count <= 0:
            return b""
        start, end = self.position, self.position + count - 1
        for origin, block in self.cache:
            if origin <= start and end < origin + len(block):
                self.position += count
                return block[start - origin:end - origin + 1]
        # Small reads include neighboring ZIP headers to avoid repeated requests.
        fetch_end = min(self.size - 1, max(end, start + 65535))
        length = fetch_end - start + 1
        if length > 100_000_000:
            raise ValueError("single range request exceeds 100 MB safety cap")
        ranges = [(offset, min(fetch_end, offset + 4_194_303)) for offset in range(start, fetch_end + 1, 4_194_304)]
        with ThreadPoolExecutor(max_workers=8) as pool:
            payload = b"".join(pool.map(lambda pair: self.range_bytes(*pair), ranges))
        if length <= 1_000_000:
            self.cache.append((start, payload))
        self.position += count
        return payload[:count]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--days", type=int, default=24)
    parser.add_argument("--max-bytes", type=int, default=2_200_000_000)
    parser.add_argument("--list-only", action="store_true")
    args = parser.parse_args()
    if not 6 <= args.days <= 30:
        parser.error("select 6 to 30 recording days")
    source = RemoteZip(disk_cache=args.output / ".range_cache")
    with zipfile.ZipFile(source) as archive:
        candidates = sorted((item for item in archive.infolist() if PATTERN.fullmatch(Path(item.filename).name)),
                            key=lambda item: datetime.strptime(Path(item.filename).stem, "F_%d_%b_%Y_%H_%M_%S"))
        by_day = {}
        for item in candidates:
            day = Path(item.filename).name[2:13]
            by_day.setdefault(day, []).append(item)
        days = list(by_day)
        if len(days) < args.days:
            raise ValueError("not enough distinct recording days")
        # Calendar-spaced choice, independent of measurements or model outcomes.
        selected_days = [days[round(index * (len(days) - 1) / (args.days - 1))] for index in range(args.days)]
        selected = [by_day[day][len(by_day[day]) // 2] for day in selected_days]
        expected_bytes = sum(item.file_size for item in selected)
        if expected_bytes > args.max_bytes:
            raise ValueError("selected uncompressed MAT files exceed the download cap")
        plan = {"source_doi": "10.15131/shef.data.27368490.v1", "archive_url": URL,
                "archive_size": SIZE, "archive_members": len(candidates), "selection": "One middle recording per calendar-spaced day; no outcome-based selection.",
                "selected_days": len(selected), "expected_mat_bytes": expected_bytes,
                "members": [{"member": item.filename, "file": Path(item.filename).name,
                             "size": item.file_size, "crc32": item.CRC} for item in selected]}
        if args.list_only:
            print(json.dumps(plan, indent=2))
            return
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "download_manifest.json").write_text(json.dumps(plan, indent=2) + "\n")
        def fetch_member(index):
            item,record=selected[index],plan['members'][index]
            target = args.output / record["file"]
            if target.is_symlink():
                raise ValueError("symlink destination refused")
            if target.exists():
                payload = target.read_bytes()
                import zlib
                if len(payload) != item.file_size or zlib.crc32(payload) != item.CRC:
                    raise ValueError(f"existing source differs: {target.name}")
            else:
                reader=RemoteZip(disk_cache=args.output/'.range_cache')
                with zipfile.ZipFile(reader) as local_archive:
                    payload = local_archive.read(item)  # verifies the member CRC.
                if len(payload) != item.file_size:
                    raise ValueError("member length mismatch")
                temporary = target.with_suffix(".mat.part")
                temporary.write_bytes(payload)
                temporary.replace(target)
            return index, hashlib.sha256(payload).hexdigest()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(fetch_member,index) for index in range(len(selected))]
            for completed,future in enumerate(as_completed(futures),1):
                index,checksum=future.result()
                plan['members'][index]['sha256']=checksum
                (args.output / "download_manifest.json").write_text(json.dumps(plan, indent=2) + "\n")
                print(f"Healthy reference {completed}/{len(selected)}: {plan['members'][index]['file']}",flush=True)
        plan["transfer_policy"] = "Bounded range reads with reusable chunk cache; resumed runs verify existing file CRCs."
        plan["status"] = "complete"
        (args.output / "download_manifest.json").write_text(json.dumps(plan, indent=2) + "\n")


if __name__ == "__main__":
    main()
