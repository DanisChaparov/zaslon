"""Fetch the classifier weights published as a GitHub Release asset."""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import httpx

REPO = os.environ.get("ZASLON_REPO", "DanisChaparov/zaslon")
ASSET = "zaslon-guard.zip"
DEFAULT_DEST = Path(__file__).resolve().parent.parent / "models" / "zaslon-guard"


def download(dest: str | Path | None = None, tag: str = "latest") -> Path:
    dest = Path(dest or DEFAULT_DEST)
    rel = "latest" if tag == "latest" else f"tags/{tag}"
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    with httpx.Client(follow_redirects=True, timeout=600, headers=headers) as c:
        meta = c.get(f"https://api.github.com/repos/{REPO}/releases/{rel}")
        meta.raise_for_status()
        asset = next(a for a in meta.json()["assets"] if a["name"] == ASSET)
        blob = c.get(asset["url"], headers={**headers, "Accept": "application/octet-stream"})
        blob.raise_for_status()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(blob.content)) as z:
        for name in z.namelist():
            target = (dest / Path(name).name).resolve()
            if target.parent != dest.resolve():
                raise ValueError(f"unsafe path in archive: {name}")
            target.write_bytes(z.read(name))
    return dest
