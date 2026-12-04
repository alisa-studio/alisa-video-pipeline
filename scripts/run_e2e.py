#!/usr/bin/env python3
"""Standalone end-to-end agent-callable CLI for Alisa's Colab video pipeline.

Zero dependencies on `project_alisa` repo paths — safe to clone/install onto any
agent host (AGY, Grok bot, Claude Code, Codex, cron).

Supports BOTH:
  - `--url https://www.instagram.com/reel/.../` (fetches public reel via `yt-dlp`)
  - `--source /path/to/reel.mp4` (uses a local MP4 directly)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from fetch_reel import extract_reel_slug, fetch_reel_from_url
from keyframe_step import (
    DEFAULT_CANONICAL_REF,
    DEFAULT_IMAGE_MODEL,
    DEFAULT_VLM_MODEL,
    run_step1_keyframe,
)
from minimax_h3_workflow import align_dim_32, align_h3_frame_length, build_h3_preprocess_ffmpeg_cmd
from wan_animate2_workflow import align_dim_16, build_preprocess_ffmpeg_cmd

DEFAULT_WAIST_UP_REF = SKILL_ROOT / "assets/alisa-waist-up-from-2026-09-26-v1.png"
DEFAULT_OUT_ROOT = SKILL_ROOT / "out"


def default_dimensions(engine: str, gpu: str) -> tuple[int, int]:
    gpu_u = gpu.upper()
    if engine == "minimax_h3":
        return (608, 1088) if gpu_u in ("G4", "H100") else (544, 960)
    if gpu_u in ("G4", "H100"):
        return (720, 1280)
    if gpu_u == "A100":
        return (576, 1024)
    return (480, 848)


def run_cmd(cmd: list[str], *, dry_run: bool = False, check: bool = True) -> subprocess.CompletedProcess | None:
    if dry_run:
        print(f"[dry-run] {' '.join(cmd)}", file=sys.stderr)
        return None
    return subprocess.run(cmd, check=check)


def ensure_colab_cli() -> str:
    exe = shutil.which("colab")
    if not exe:
        raise RuntimeError(
            "google-colab-cli (`colab`) not found on PATH. Install via: uv tool install google-colab-cli"
        )
    return exe


def resolve_job_id(args: argparse.Namespace) -> str:
    if args.job_id:
        return args.job_id
    if args.url:
        return extract_reel_slug(args.url)
    stem = Path(args.source).stem
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem).strip("_")
    return safe or f"reel_{int(time.time())}"


def prepare_single_job_inputs(
    args: argparse.Namespace, job_id: str, work_dir: Path
) -> tuple[dict[str, Any], list[tuple[Path, str]]]:
    work_dir.mkdir(parents=True, exist_ok=True)
    engine = args.engine
    gpu = args.gpu.upper()
    def_w, def_h = default_dimensions(engine, gpu)

    fetch_info: dict[str, Any] | None = None
    if args.url:
        cookies = Path(args.cookies_file).expanduser().resolve() if args.cookies_file else None
        fetch_info = fetch_reel_from_url(
            args.url,
            work_dir,
            filename=f"{job_id}_downloaded.mp4",
            cookies_file=cookies,
            dry_run=args.dry_run,
        )
        if args.dry_run and fetch_info.get("command"):
            print(f"[dry-run] {' '.join(fetch_info['command'])}", file=sys.stderr)
        src_video = Path(fetch_info["video_path"])
    else:
        src_video = Path(args.source).expanduser().resolve()
        if not args.dry_run and not src_video.exists():
            raise FileNotFoundError(f"Source reel not found: {src_video}")

    if engine == "minimax_h3":
        width = align_dim_32(args.width or def_w)
        height = align_dim_32(args.height or def_h)
        target_fps = 24.0
        duration_sec = args.duration if args.duration is not None else 5.0
        h3_frames = align_h3_frame_length(duration_sec, fps=24.0)
        prep_duration = (h3_frames / 24.0) + 0.10
    else:
        width = align_dim_16(args.width or def_w)
        height = align_dim_16(args.height or def_h)
        target_fps = float(args.fps or 16.0)
        total_frames = 81 + (args.segments - 1) * 80
        prep_duration = args.duration if args.duration is not None else (total_frames / target_fps) + 0.15
        duration_sec = prep_duration

    prep_video_name = f"{job_id}_prep_{width}x{height}_{int(target_fps)}fps.mp4"
    prep_video_path = work_dir / prep_video_name
    if engine == "minimax_h3":
        ff_cmd = build_h3_preprocess_ffmpeg_cmd(
            str(src_video),
            str(prep_video_path),
            width=width,
            height=height,
            trim_start_sec=args.trim_start,
            duration_sec=prep_duration,
            keep_audio=not args.no_audio,
        )
    else:
        ff_cmd = build_preprocess_ffmpeg_cmd(
            str(src_video),
            str(prep_video_path),
            width=width,
            height=height,
            target_fps=target_fps,
            trim_start_sec=args.trim_start,
            duration_sec=prep_duration,
            keep_audio=not args.no_audio,
        )
    run_cmd(ff_cmd, dry_run=args.dry_run)

    uploads: list[tuple[Path, str]] = [
        (prep_video_path, f"/content/alisa_job/{prep_video_name}"),
    ]

    step1_plan: dict[str, Any] | None = None
    char_prompt = args.character_prompt or ""
    motion_prompt = args.motion_prompt or ""
    uploaded_refs: list[str] = []

    if engine == "minimax_h3":
        ref1 = Path(args.alisa_ref).expanduser().resolve()
        uploads.append((ref1, f"/content/alisa_job/{ref1.name}"))
        uploaded_refs.append(ref1.name)
        if DEFAULT_WAIST_UP_REF.exists():
            uploads.append((DEFAULT_WAIST_UP_REF, f"/content/alisa_job/{DEFAULT_WAIST_UP_REF.name}"))
            uploaded_refs.append(DEFAULT_WAIST_UP_REF.name)
    else:
        if args.keyframe and args.keyframe != "auto":
            kf_path = Path(args.keyframe).expanduser().resolve()
            if not args.dry_run and not kf_path.exists():
                raise FileNotFoundError(f"Keyframe image not found: {kf_path}")
        else:
            if args.dry_run:
                kf_path = work_dir / "alisa_keyframe.png"
                step1_plan = {"alisa_keyframe": str(kf_path), "dry_run": True}
            else:
                step1_plan = run_step1_keyframe(
                    prep_video_path,
                    work_dir,
                    alisa_ref=Path(args.alisa_ref).expanduser().resolve(),
                    provider=args.keyframe_provider,
                    image_model=args.image_model,
                    vlm_model=args.vlm_model,
                    explicit_time_sec=args.keyframe_time,
                    edit_notes=args.edit_note,
                    outfit_note=args.outfit_note,
                    need_auto_prompts=(not char_prompt or not motion_prompt),
                )
                kf_path = Path(step1_plan["alisa_keyframe"])
                if not char_prompt and step1_plan.get("character_background_prompt"):
                    char_prompt = step1_plan["character_background_prompt"]
                if not motion_prompt and step1_plan.get("motion_prompt"):
                    motion_prompt = step1_plan["motion_prompt"]
        uploads.append((kf_path, f"/content/alisa_job/{kf_path.name}"))
        uploaded_refs.append(kf_path.name)

    remote_job = {
        "job_id": job_id,
        "engine": engine,
        "uploaded_video": prep_video_name,
        "uploaded_references": uploaded_refs,
        "width": width,
        "height": height,
        "target_fps": target_fps,
        "num_segments": args.segments,
        "duration_sec": duration_sec,
        "character_background_prompt": char_prompt,
        "motion_prompt": motion_prompt,
        "prompt": args.prompt or "",
        "use_turbo_4step": not args.no_turbo,
        "keep_source_audio": not args.no_audio,
        "seed": args.seed,
        "stage_to_ssd": True,
        "destinations": args.destinations,
        "instagram_auto_forward": not args.no_ig_forward,
        "video_call_ref_candidate": args.video_call_ref,
        "tags": args.tags,
        "caption_draft": args.caption or "",
        "source_fetch": fetch_info,
        "step1_plan": step1_plan,
    }
    return remote_job, uploads


def execute_on_colab(
    remote_job: dict[str, Any],
    uploads: list[tuple[Path, str]],
    out_dir: Path,
    *,
    gpu: str,
    session_name: str,
    reuse_session: bool,
    keep_session: bool,
    colab_auth: str | None,
    dry_run: bool,
) -> dict[str, Any]:
    if not dry_run:
        ensure_colab_cli()

    out_dir.mkdir(parents=True, exist_ok=True)
    job_json_local = out_dir / "job.json"
    if not dry_run:
        job_json_local.write_text(json.dumps(remote_job, indent=2, ensure_ascii=False), encoding="utf-8")

    colab_prefix = ["colab"] + (["--auth", colab_auth] if colab_auth else [])
    created_session = False
    try:
        if not reuse_session:
            new_cmd = [*colab_prefix, "new", "-s", session_name, "--gpu", gpu.upper()]
            if gpu.upper() in ("A100", "T4"):
                new_cmd.append("--high-mem")
            run_cmd(new_cmd, dry_run=dry_run)
            created_session = True
            run_cmd([*colab_prefix, "drivemount", "-s", session_name], dry_run=dry_run)

        if dry_run:
            print(f"[dry-run] {' '.join(colab_prefix)} exec -s {session_name} (mkdir -p /content/alisa_job/out)", file=sys.stderr)
        else:
            subprocess.run(
                [*colab_prefix, "exec", "-s", session_name, "--timeout", "60"],
                input="from pathlib import Path; Path('/content/alisa_job/out').mkdir(parents=True, exist_ok=True)\n",
                text=True,
                check=True,
            )

        all_uploads = [
            (SCRIPTS_DIR / "wan_animate2_workflow.py", "/content/alisa_job/wan_animate2_workflow.py"),
            (SCRIPTS_DIR / "minimax_h3_workflow.py", "/content/alisa_job/minimax_h3_workflow.py"),
            (job_json_local, "/content/alisa_job/job.json"),
            *uploads,
        ]
        for local_p, remote_p in all_uploads:
            run_cmd([*colab_prefix, "upload", "-s", session_name, str(local_p), remote_p], dry_run=dry_run)

        run_cmd(
            [*colab_prefix, "exec", "-s", session_name, "--timeout", "0", "-f", str(SCRIPTS_DIR / "remote_worker.py")],
            dry_run=dry_run,
        )

        job_id = remote_job["job_id"]
        downloaded: dict[str, str] = {}
        for key, fname in [
            ("video", f"{job_id}.mp4"),
            ("compare", f"{job_id}.compare.mp4"),
            ("poster", f"{job_id}.poster.jpg"),
            ("meta", f"{job_id}.meta.json"),
        ]:
            remote_file = f"/content/alisa_job/out/{job_id}/{fname}"
            local_file = out_dir / fname
            run_cmd(
                [*colab_prefix, "download", "-s", session_name, remote_file, str(local_file)],
                dry_run=dry_run,
                check=(key in ("video", "meta")),
            )
            downloaded[key] = str(local_file)

        return {
            "ok": True,
            "job_id": job_id,
            "engine": remote_job["engine"],
            "gpu": gpu.upper(),
            "session": session_name,
            "session_kept": keep_session,
            "dry_run": dry_run,
            "source_fetch": remote_job.get("source_fetch"),
            "step1_plan": remote_job.get("step1_plan"),
            "outputs": downloaded,
        }
    finally:
        if created_session and not keep_session:
            print(f"[cleanup] stopping Colab session {session_name} to protect Compute Units...", file=sys.stderr)
            run_cmd([*colab_prefix, "stop", "-s", session_name], dry_run=dry_run, check=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Standalone agent-callable CLI for Alisa's Colab GPU video pipeline."
    )
    src_group = p.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--source", help="Local path to handpicked source reel (.mp4)")
    src_group.add_argument("--url", help="Public Instagram Reel (or short video) URL downloaded via yt-dlp")

    p.add_argument("--job-id", default=None, help="Unique job ID (auto-derived from URL/filename if omitted)")
    p.add_argument("--cookies-file", default=None, help="Optional Netscape cookies.txt for yt-dlp (or set IG_COOKIES_FILE)")
    p.add_argument(
        "--engine",
        default="wan_animate_2_distill",
        choices=["wan_animate_2_distill", "wan_animate_2_base", "minimax_h3"],
        help="Generation engine (default: wan_animate_2_distill 2-step workflow)",
    )
    p.add_argument("--gpu", default="G4", choices=["L4", "G4", "A100", "T4"], help="Colab GPU tier (default: G4)")
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--height", type=int, default=None)
    p.add_argument("--fps", type=float, default=None)
    p.add_argument("--segments", type=int, default=1, help="Wan-Animate-2 81-frame segments (1=~5s, 2=~10s @ 16fps)")
    p.add_argument("--trim-start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=None)
    p.add_argument("--seed", type=int, default=104201)

    p.add_argument("--keyframe", default="auto", help="'auto' (Step 1 Gemini edit) or path to an existing PNG keyframe")
    p.add_argument("--keyframe-only", action="store_true", help="Stop after Step 1 so caller can review alisa_keyframe.png")
    p.add_argument("--keyframe-time", type=float, default=None)
    p.add_argument("--keyframe-provider", default="openrouter", choices=["openrouter", "gemini"])
    p.add_argument("--image-model", default=None, help=f"Override Gemini image-edit model (default: {DEFAULT_IMAGE_MODEL})")
    p.add_argument("--vlm-model", default=DEFAULT_VLM_MODEL)
    p.add_argument("--alisa-ref", default=str(DEFAULT_CANONICAL_REF), help="Canonical Alisa reference PNG (bundled by default)")
    p.add_argument(
        "--edit-note",
        action="append",
        default=[],
        help="Visual modification for Step 1 (repeatable: clothes color/style, hairstyle, accessories, lighting, etc.)",
    )
    p.add_argument("--outfit-note", default=None, help="Backward-compatible alias for --edit-note")

    p.add_argument("--character-prompt", default=None)
    p.add_argument("--motion-prompt", default=None)
    p.add_argument("--prompt", default=None)
    p.add_argument("--no-turbo", action="store_true")
    p.add_argument("--no-audio", action="store_true")

    p.add_argument("--destinations", nargs="+", default=["feed", "chat_stock"])
    p.add_argument("--no-ig-forward", action="store_true")
    p.add_argument("--video-call-ref", action="store_true")
    p.add_argument("--tags", nargs="*", default=[])
    p.add_argument("--caption", default="")

    p.add_argument("--colab-auth", default=None, choices=["oauth2", "adc"], help="Colab CLI auth mode (use 'adc' on headless Linux servers)")
    p.add_argument("--session", default=None)
    p.add_argument("--reuse-session", action="store_true")
    p.add_argument("--keep-session", action="store_true")
    p.add_argument("--out-dir", default=None, help="Local output folder (default: <skill>/out/<job_id>)")
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    job_id = resolve_job_id(args)

    out_dir = Path(args.out_dir).expanduser().resolve() if args.out_dir else (DEFAULT_OUT_ROOT / job_id)
    work_dir = out_dir / "work"
    remote_job, uploads = prepare_single_job_inputs(args, job_id, work_dir)

    if args.keyframe_only:
        summary = {
            "ok": True,
            "stage": "step1_keyframe_only",
            "job_id": job_id,
            "work_dir": str(work_dir),
            "source_fetch": remote_job.get("source_fetch"),
            "step1_plan": remote_job.get("step1_plan"),
            "character_background_prompt": remote_job.get("character_background_prompt"),
            "motion_prompt": remote_job.get("motion_prompt"),
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    session_name = args.session or f"alisa-vid-{int(time.time())}"
    if args.reuse_session and not args.session:
        parser.error("--reuse-session requires --session <name>")

    result = execute_on_colab(
        remote_job,
        uploads,
        out_dir,
        gpu=args.gpu,
        session_name=session_name,
        reuse_session=args.reuse_session,
        keep_session=args.keep_session,
        colab_auth=args.colab_auth,
        dry_run=args.dry_run,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
