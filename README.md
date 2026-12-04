# Alisa Video Pipeline — Standalone Skill Repo

Self-contained Agent Skill + Python CLI for turning public Instagram Reels (or local MP4s) into SFW Alisa videos using **Gemini keyframe editing** + **Google Colab Pro GPUs (`L4` / `G4`)** via `google-colab-cli`.

Designed to live in its own repository and be dropped straight into **AGY**, **Grok bot**, **Claude Code**, **Codex**, or any macOS/Linux host.

## Quick Setup (Any Host)

```bash
# 1. System tools
brew install ffmpeg yt-dlp          # macOS (or apt install ffmpeg + uv tool install yt-dlp on Linux)
uv tool install google-colab-cli    # Official Google Colab CLI

# 2. Optional: install `alisa-video` CLI globally from this folder
uv tool install .

# 3. Authenticate Google Colab Pro
# On macOS / desktop:
colab usage
# On a headless Linux server (e.g. Grok bot host):
# gcloud auth application-default login \
#   --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
# Then pass `--colab-auth adc` when calling `run_e2e.py`.

# 4. API key for Step 1 Gemini keyframe generation
export OPENROUTER_API_KEY="sk-or-..."
# (Or set GEMINI_API_KEY and pass `--keyframe-provider gemini`)
```

## Notes on Instagram Reel Downloading (`--url`)

- Uses `yt-dlp` for **public** Instagram Reel URLs (clean MP4 + audio + caption metadata).
- On a residential Mac IP, `yt-dlp` handles occasional public reels cleanly.
- On a cloud VPS (e.g., Grok bot running on datacenter IPs), Instagram frequently rate-limits or requires login for unauthenticated requests. If that happens:
  - Pass an explicitly exported cookies file via `--cookies-file /path/to/cookies.txt` (or `IG_COOKIES_FILE`), **or**
  - Download the MP4 on a residential machine / approved media provider and pass `--source /path/to/reel.mp4`.

## Publishing as Its Own GitHub Repo

This directory is 100% self-contained. To push it as a standalone repo (e.g. `tonyfung99/alisa-video-skill`):

```bash
cd standalone-skills/alisa-video-pipeline
git init && git add . && git commit -m "Initial standalone Alisa video pipeline skill"
gh repo create tonyfung99/alisa-video-skill --private --source=. --push
```

## Running Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```
