"""Resumable, verified download of the pinned Qwen3-Coder BF16 checkpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import time

import requests
from huggingface_hub import HfApi, hf_hub_download, hf_hub_url

REPO = "Qwen/Qwen3-Coder-30B-A3B-Instruct"
REVISION = "b2cff646eb4bb1d68355c01b18ae02e7cf42d120"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def download_shard(file, destination):
    target = destination / file.rfilename
    partial = target.with_suffix(".part")
    expected = file.lfs.sha256
    if target.is_file() and target.stat().st_size == file.size and digest(target) == expected:
        return
    url = hf_hub_url(REPO, file.rfilename, revision=REVISION)
    stalls = 0
    while (start := partial.stat().st_size if partial.exists() else 0) < file.size:
        end = min(start + 64 * 1024**2, file.size) - 1
        try:
            with requests.get(url, params={"range_start": start},
                              headers={"Range": f"bytes={start}-{end}"},
                              stream=True, timeout=(15, 20)) as response:
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{file.size}":
                    raise RuntimeError("unexpected byte range from checkpoint server")
                with partial.open("ab") as handle:
                    for chunk in response.iter_content(chunk_size=256 * 1024):
                        handle.write(chunk)
        except (requests.RequestException, RuntimeError) as error:
            advanced = partial.exists() and partial.stat().st_size > start
            stalls = 0 if advanced else stalls + 1
            if stalls >= 8:
                raise RuntimeError(f"{file.rfilename}: eight attempts without progress") from error
            time.sleep(min(2 ** stalls, 30))
            continue
        stalls = 0
    if partial.stat().st_size != file.size or digest(partial) != expected:
        raise RuntimeError(f"{file.rfilename}: SHA-256 or size mismatch")
    partial.replace(target)
    print(f"Verified {file.rfilename} ({file.size:,} bytes)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True, token=False)
    files = [file for file in info.siblings if file.rfilename.endswith(".safetensors")]
    if not files or any(not file.lfs or not file.size for file in files):
        raise RuntimeError("missing shard metadata")
    if args.verify_only:
        for file in files:
            target = args.destination / file.rfilename
            if not target.is_file() or target.stat().st_size != file.size or digest(target) != file.lfs.sha256:
                raise RuntimeError(f"{file.rfilename}: missing or failed verification")
            print(f"Verified {file.rfilename} ({file.size:,} bytes)", flush=True)
        return
    for file in info.siblings:
        if file.rfilename.endswith((".json", ".jinja")):
            hf_hub_download(REPO, file.rfilename, revision=REVISION, local_dir=args.destination, token=False)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_shard, file, args.destination) for file in files]
        for future in futures:
            future.result()
    print(f"Verified {len(files)} shards in {args.destination}", flush=True)


if __name__ == "__main__":
    main()
