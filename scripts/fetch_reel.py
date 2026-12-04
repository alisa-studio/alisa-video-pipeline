"""Download a public Instagram Reel (or other public short video URL) via `yt-dlp`.

Intentionally keeps things simple and compliant:
- Uses standard `yt-dlp` for public URLs (no anti-bot / CAPTCHA bypass).
- Supports an optional `--cookies-file` (`IG_COOKIES_FILE` env var) if the user
  explicitly supplies their own exported cookies file.
- Fails cleanly with a clear error message when Instagram rate-limits or requires
  login so the caller/agent can fall back to passing a local `--source <file.mp4>`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse


def extract_reel_slug(url: str) -> str:
    """Derive a safe, filesystem-friendly short ID from an Instagram Reel or video URL."""
    parsed = urlparse(url.strip())
    parts = [p for p in parsed.path.split("/") if p]
    for marker in ("reel", "reels", "p", "tv", "shorts"):
        if marker in parts:
            idx = parts.index(marker)
            if idx + 1 < len(parts):
                slug = re.sub(r"[^A-Za-z0-9_-]", "", parts[idx + 1])[:32]
                if slug:
                    return f"ig_{slug}"
    tail = re.sub(r"[^A-Za-z0-9_-]", "", parts[-1])[:24] if parts else "reel"
    return f"url_{tail or 'reel'}"


def build_ytdlp_cmd(
    url: str,
    out_mp4: Path,
    *,
    cookies_file: Path | None = None,
) -> list[str]:
    """Build the `yt-dlp` command to fetch a clean H.264/AAC MP4 + info JSON."""
    cmd = [
        "yt-dlp",
        "--no-playlist",
        "-f",
        "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
        "--merge-output-format",
        "mp4",
        "--write-info-json",
        "-o",
        str(out_mp4),
    ]
    if cookies_file is not None:
        cmd.extend(["--cookies", str(cookies_file)])
    cmd.append(url.strip())
    return cmd


def fetch_reel_from_url(
    url: str,
    out_dir: Path,
    *,
    filename: str = "source_reel.mp4",
    cookies_file: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Download a public reel URL into `out_dir/filename` and return path + metadata."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid video URL: {url!r}")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / filename

    resolved_cookies = cookies_file
    if resolved_cookies is None:
        env_cookies = os.environ.get("IG_COOKIES_FILE", "").strip()
        if env_cookies:
            resolved_cookies = Path(env_cookies).expanduser().resolve()

    if resolved_cookies is not None and not dry_run and not resolved_cookies.exists():
        raise FileNotFoundError(f"Cookies file not found: {resolved_cookies}")

    cmd = build_ytdlp_cmd(url, out_mp4, cookies_file=resolved_cookies)
    if dry_run:
        return {
            "url": url.strip(),
            "slug": extract_reel_slug(url),
            "video_path": str(out_mp4),
            "command": cmd,
            "dry_run": True,
        }

    if not shutil.which("yt-dlp"):
        raise RuntimeError(
            "`yt-dlp` is not installed. Install via `brew install yt-dlp` or `uv tool install yt-dlp`, "
            "or pass a local file with `--source /path/to/reel.mp4`."
        )

    proc = subprocess.run(cmd, text=True, capture_output=True)
    if proc.returncode != 0 or not out_mp4.exists():
        err_tail = (proc.stderr or proc.stdout or "").strip()[-600:]
        raise RuntimeError(
            "Failed to download reel via yt-dlp (Instagram may require login or rate-limited this IP). "
            "Fall back to passing a local MP4 via `--source /path/to/reel.mp4`.\n"
            f"yt-dlp output: {err_tail}"
        )

    info_json_path = Path(f"{out_mp4}.info.json")
    if not info_json_path.exists():
        alt_info = out_mp4.with_suffix(".info.json")
        info_json_path = alt_info if alt_info.exists() else info_json_path

    meta: dict[str, Any] = {}
    if info_json_path.exists():
        try:
            raw = json.loads(info_json_path.read_text(encoding="utf-8"))
            meta = {
                "title": raw.get("title"),
                "uploader": raw.get("uploader") or raw.get("channel"),
                "duration": raw.get("duration"),
                "width": raw.get("width"),
                "height": raw.get("height"),
                "description": (raw.get("description") or "")[:400],
            }
        except Exception:
            meta = {}

    return {
        "url": url.strip(),
        "slug": extract_reel_slug(url),
        "video_path": str(out_mp4),
        "metadata": meta,
        "dry_run": False,
    }
