---
name: alisa-video-pipeline
description: Standalone SFW video generation skill for Alisa. Fetches a public Instagram Reel URL (via yt-dlp) or takes a local MP4, runs Step 1 clear-face frame selection + Gemini Alisa keyframe editing (with optional outfit change), renders on Google Colab Pro GPUs (L4/G4) via google-colab-cli using Wan-Animate-2 or MiniMax H3, downloads outputs locally, and terminates the GPU VM automatically.
---

# Alisa Video Pipeline (Standalone Skill)

Self-contained skill package with bundled canonical Alisa references (`assets/alisa-full-body-reference-2026-09-26-v1.png` and `assets/alisa-waist-up-from-2026-09-26-v1.png`), headless Colab runner (`scripts/run_e2e.py` + `scripts/remote_worker.py`), and optional interactive notebooks (`notebooks/`). Runs from any directory or agent host (AGY, Grok bot, Claude Code, Codex) with zero dependency on `project_alisa`.

## Prerequisites

- `ffmpeg` + `ffprobe` on `PATH`
- `yt-dlp` on `PATH` (only required when using `--url`)
- `google-colab-cli` installed (`uv tool install google-colab-cli`) and authenticated (`colab usage` on macOS, or `--colab-auth adc` on headless Linux)
- `OPENROUTER_API_KEY` (default Step 1 provider) or `GEMINI_API_KEY` (with `--keyframe-provider gemini`)

## Standard Agent Commands

Run from this skill directory (or anywhere if installed via `uv tool install .` as `alisa-video`):

### 1. Direct from a Public Instagram Reel URL (One-Shot E2E)

```bash
python3 scripts/run_e2e.py \
  --url "https://www.instagram.com/reel/<SHORTCODE>/" \
  --gpu G4 \
  --segments 2 \
  --edit-note "change the top to pastel blue" \
  --edit-note "style her hair in a loose low ponytail"
```

- Pass `--edit-note` as many times as needed for any Step 1 tweak (clothes color/style, hairstyle, accessories, makeup, lighting); it updates both the Gemini keyframe edit and the generated `character_background_prompt` + `video_description` so Wan-Animate-2 never fights the edited keyframe. (`--outfit-note` also works as a shortcut alias.)

- Auto-derives `--job-id ig_<SHORTCODE>` if omitted.
- If Instagram rate-limits or requires login for a URL, `fetch_reel.py` fails cleanly — ask the user for a local MP4 and re-run with `--source /path/to/reel.mp4` (never attempt to bypass login walls or CAPTCHAs).

### 2. Recommended Two-Phase Flow (Verify Alisa Keyframe Before Spending Colab CUs)

```bash
# Phase A: Download reel + pick clearest face frame + generate Alisa keyframe (0 Colab CUs)
python3 scripts/run_e2e.py \
  --url "https://www.instagram.com/reel/<SHORTCODE>/" \
  --job-id reel_002 \
  --outfit-note "change the top to pastel blue" \
  --keyframe-only

# Phase B: After inspecting out/reel_002/work/alisa_keyframe.png, render on Colab G4 + auto-stop VM
python3 scripts/run_e2e.py \
  --source out/reel_002/work/reel_002_downloaded.mp4 \
  --job-id reel_002 \
  --keyframe out/reel_002/work/alisa_keyframe.png \
  --gpu G4 \
  --segments 2
```

### 3. Choosing Engine & Duration

| Reel Type | `--engine` | Best `--gpu` | Duration Control |
| :--- | :--- | :--- | :--- |
| **Fixed-camera / gesture / talking / dance** *(default)* | `wan_animate_2_distill` | `G4` (`720×1280`) or `L4` (`480×848`) | `--segments 1` (~5s), `2` (~10s), `3` (~15s) @ 16 fps |
| **Moving-camera / handheld / POV vlog** | `minimax_h3` | `G4` (`608×1088`, 4-step Turbo) | `--duration 5.0` to `15.0` (24 fps) |

### 4. Batching on One Warm Session

Pass `--session alisa-batch --keep-session` on job 1, `--session alisa-batch --reuse-session --keep-session` on middle jobs, and omit `--keep-session` on the final job (or run `colab stop -s alisa-batch`).

## Outputs & Safety Rules

- Stdout emits a single JSON summary with paths under `out/<job_id>/` (also mirrored to `MyDrive/alisa_video_pipeline/outbox/<job_id>/`):
  - `<job_id>.mp4` (clean standalone Alisa video for Feed → Grok bot Instagram forwarding, and Chat Stock)
  - `<job_id>.compare.mp4` (side-by-side QA)
  - `<job_id>.poster.jpg` (Feed thumbnail)
  - `<job_id>.meta.json` (provenance + structured `video_description` (`summary`, `scene`, `outfit`, `activity`, `mood`, `time_of_day`, `camera_style`) + tags + destination flags — ready for the Feed Creative Director)
- **SFW content only.**
- **CU protection:** `run_e2e.py` always runs `colab stop` in `finally:` unless `--keep-session` is passed. Check remaining balance with `colab usage`.
