"""Fetch the classifier weights published as a GitHub Release asset."""
from __future__ import annotations

import io
import os
import zipfile
from pathlib import Path

import httpx

REPO = os.environ.get("ZASLON_REPO", "DanisChaparov/zaslon")
# guard: mDeBERTa-v3-base, best accuracy; lite: multilingual-e5-small, ~6x faster on CPU
VARIANTS = ("guard", "lite")
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def download(dest: str | Path | None = None, tag: str = "latest", variant: str = "guard") -> Path:
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    asset_name = f"zaslon-{variant}.zip"
    dest = Path(dest or MODELS_DIR / f"zaslon-{variant}")
    rel = "latest" if tag == "latest" else f"tags/{tag}"
    headers = {"Accept": "application/vnd.github+json"}
    if os.environ.get("GITHUB_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['GITHUB_TOKEN']}"
    with httpx.Client(follow_redirects=True, timeout=600, headers=headers) as c:
        meta = c.get(f"https://api.github.com/repos/{REPO}/releases/{rel}")
        meta.raise_for_status()
        asset = next(a for a in meta.json()["assets"] if a["name"] == asset_name)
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
