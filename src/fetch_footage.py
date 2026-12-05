"""Fetch construction-site footage from the internet (run in Colab).

The dev sandbox blocks media CDNs, but Google Colab has unrestricted internet,
so this module is meant to run there. It pulls Creative-Commons construction
footage from Wikimedia Commons (no API key, legally reusable with attribution)
and can also grab any direct video URL or a CC-licensed YouTube clip via yt-dlp.

Everything downloaded is INTERNET STOCK FOOTAGE, not genuinely "local site"
footage - keep the printed attribution and note that in your technical note.

Run in Colab:
    from src import fetch_footage as ff
    clips = ff.from_wikimedia(count=3)      # -> list of local .webm paths
    # or a specific direct/CC URL:
    clip = ff.from_url("https://example.com/site.mp4")
Then feed a clip into local_labeling / pipeline.
"""
from __future__ import annotations

import urllib.parse
import urllib.request
from pathlib import Path

from . import config

# Curated Creative-Commons (CC BY-SA 4.0) construction-site clips on Wikimedia
# Commons. These show UK building sites with workers in hi-vis vests and hard
# hats - good coverage of helmet / vest / no-helmet / no-vest cases.
# Attribution: see each file's page at
#   https://commons.wikimedia.org/wiki/File:<name>
WIKIMEDIA_CLIPS = [
    "Building construction Moira Close Broadwater Farm Haringey 2025 11.webm",
    "Building construction Moira Close Broadwater Farm Haringey 2025 12.webm",
    "Building construction Moira Close Broadwater Farm Haringey 2025 13.webm",
    "Building construction Moira Close Broadwater Farm Haringey 2025 16.webm",
    "Building construction Moira Close Broadwater Farm Haringey 2025 19.webm",
]

FOOTAGE_DIR = config.DATA_DIR / "footage"


def _download(url: str, dest: Path, tries: int = 5) -> Path:
    import time

    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(
        url, headers={"User-Agent": "CVPROJECT-student/1.0 (educational use)"}
    )
    last = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
                f.write(r.read())
            return dest
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}: {last}")


def from_wikimedia(count: int = 3, dest_dir: Path | None = None) -> list[Path]:
    """Download `count` CC-licensed construction clips from Wikimedia Commons."""
    dest_dir = Path(dest_dir or FOOTAGE_DIR)
    out: list[Path] = []
    for name in WIKIMEDIA_CLIPS[:count]:
        url = "https://commons.wikimedia.org/wiki/Special:FilePath/" + urllib.parse.quote(name)
        dest = dest_dir / name.replace(" ", "_")
        print(f"downloading: {name}")
        out.append(_download(url, dest))
        page = "https://commons.wikimedia.org/wiki/File:" + urllib.parse.quote(name)
        print(f"  attribution (CC BY-SA 4.0): {page}")
    print(f"\n{len(out)} clip(s) -> {dest_dir}")
    print("NOTE: internet stock footage, not self-recorded local footage.")
    return out


def from_url(url: str, dest_dir: Path | None = None) -> Path:
    """Download a direct video URL, or a CC-licensed video via yt-dlp.

    A plain .mp4/.webm URL is fetched directly. Anything else is handed to
    yt-dlp (install with `pip install yt-dlp`). Only download content you are
    licensed to reuse (Creative Commons / public domain / your own).
    """
    dest_dir = Path(dest_dir or FOOTAGE_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)

    if url.lower().split("?")[0].endswith((".mp4", ".webm", ".avi", ".mov")):
        name = Path(urllib.parse.urlparse(url).path).name
        return _download(url, dest_dir / name)

    # fall back to yt-dlp for page URLs (e.g. a CC-licensed YouTube clip)
    try:
        import yt_dlp
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("pip install yt-dlp to fetch from this URL") from e

    opts = {
        "format": "mp4/bestvideo",
        "outtmpl": str(dest_dir / "%(id)s.%(ext)s"),
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    return dest_dir / f"{info['id']}.{info.get('ext', 'mp4')}"
