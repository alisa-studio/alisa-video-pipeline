"""Headless Colab GPU worker executed via `colab exec -s <session> --timeout 0 -f remote_worker.py`.

Expects `/content/alisa_job/job.json` + uploaded media + `wan_animate2_workflow.py` /
`minimax_h3_workflow.py` in `/content/alisa_job/`, and Google Drive mounted at
`/content/drive`. Writes rendered artifacts both to Google Drive outbox and to
`/content/alisa_job/out/` for direct `colab download`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

JOB_DIR = Path("/content/alisa_job")
if str(JOB_DIR) not in sys.path:
    sys.path.insert(0, str(JOB_DIR))

import requests
import torch

from minimax_h3_workflow import (
    DEFAULT_ALISA_RECAST_PROMPT,
    H3_HF_MODEL_SPECS,
    MiniMaxH3RecastJobConfig,
    align_dim_32,
    align_h3_frame_length,
    build_minimax_h3_recast_prompt,
)
from wan_animate2_workflow import (
    DEFAULT_ALISA_APPEARANCE,
    DEFAULT_NEGATIVE_PROMPT,
    HF_MODEL_SPECS as WAN_HF_MODEL_SPECS,
    WanAnimate2JobConfig,
    align_dim_16,
    build_wan_animate2_prompt,
)

COMFY_DIR = Path("/content/ComfyUI")
COMFY_LOG = Path("/content/comfyui.log")
COMFY_URL = "http://127.0.0.1:8188"
DRIVE_ROOT = Path("/content/drive/MyDrive/alisa_video_pipeline")
DRIVE_MODELS = DRIVE_ROOT / "models"
DRIVE_OUTBOX = DRIVE_ROOT / "outbox"
MODEL_SUBDIRS = ["diffusion_models", "text_encoders", "clip_vision", "vae", "loras"]


def log(msg: str) -> None:
    print(msg, flush=True)


def detect_gpu_profile() -> dict:
    assert torch.cuda.is_available(), "No CUDA GPU detected on Colab runtime!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    with open("/proc/meminfo") as f:
        mem_kb = next(int(line.split()[1]) for line in f if line.startswith("MemTotal:"))
    sys_ram_gb = mem_kb / (1024 ** 2)

    if vram_gb >= 70:
        vram_flag = "--highvram"
        wan_w, wan_h, wan_cache_dev, wan_cache_dtype = 720, 1280, "gpu", "int8"
        h3_w, h3_h = 608, 1088
    elif vram_gb >= 36:
        vram_flag = ""
        wan_w, wan_h, wan_cache_dev, wan_cache_dtype = 576, 1024, "cpu", "int8"
        h3_w, h3_h = 544, 960
    elif vram_gb >= 20:
        vram_flag = ""
        wan_w, wan_h, wan_cache_dev, wan_cache_dtype = 480, 848, "cpu", "int4"
        h3_w, h3_h = 544, 960
    else:
        vram_flag = "--lowvram"
        wan_w, wan_h, wan_cache_dev, wan_cache_dtype = 480, 848, "cpu", "int4"
        h3_w, h3_h = 544, 960

    profile = {
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "sys_ram_gb": round(sys_ram_gb, 1),
        "vram_flag": vram_flag,
        "wan_defaults": (wan_w, wan_h, wan_cache_dev, wan_cache_dtype),
        "h3_defaults": (h3_w, h3_h),
    }
    log(f"[gpu] {gpu_name} ({vram_gb:.1f} GB VRAM, {sys_ram_gb:.1f} GB RAM, flag={vram_flag or 'dynamic'})")
    return profile


def ensure_comfyui() -> None:
    if not COMFY_DIR.exists():
        log("[setup] Cloning ComfyUI...")
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/Comfy-Org/ComfyUI.git", str(COMFY_DIR)],
            check=True,
        )
        subprocess.run(
            ["pip", "install", "-q", "-r", str(COMFY_DIR / "requirements.txt"), "huggingface_hub[hf_transfer]"],
            check=True,
        )
    else:
        log("[setup] ComfyUI already present on /content/ComfyUI.")


def ensure_models(engine: str, *, stage_to_ssd: bool = True) -> None:
    assert Path("/content/drive/MyDrive").exists(), (
        "Google Drive is not mounted at /content/drive. Run `colab drivemount` before executing worker."
    )
    for sub in MODEL_SUBDIRS:
        (DRIVE_MODELS / sub).mkdir(parents=True, exist_ok=True)
    DRIVE_OUTBOX.mkdir(parents=True, exist_ok=True)

    if engine == "minimax_h3":
        specs = H3_HF_MODEL_SPECS
    else:
        specs = [s for s in WAN_HF_MODEL_SPECS if engine in s["required_for"]]

    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    from huggingface_hub import hf_hub_download

    drive_files: list[tuple[str, Path]] = []
    for spec in specs:
        sub = spec["local_subdir"]
        fname = Path(spec["filename"]).name
        target = DRIVE_MODELS / sub / fname
        if target.exists() and target.stat().st_size > 1_000_000:
            log(f"[models] cached on Drive: {fname} ({target.stat().st_size / 1e9:.2f} GB)")
        else:
            log(f"[models] downloading {spec['repo_id']}/{spec['filename']} to Drive...")
            hf_hub_download(
                repo_id=spec["repo_id"],
                filename=spec["filename"],
                local_dir=str(DRIVE_MODELS),
                local_dir_use_symlinks=False,
            )
        drive_files.append((sub, target))

    local_free_gb = shutil.disk_usage("/content").free / (1024 ** 3)
    needed_gb = sum(f.stat().st_size for _, f in drive_files) / (1024 ** 3)
    use_ssd = stage_to_ssd and local_free_gb >= (needed_gb + 15.0)

    if use_ssd:
        log(f"[models] staging {needed_gb:.1f} GB onto fast local SSD ({local_free_gb:.1f} GB free)...")
        for sub in MODEL_SUBDIRS:
            dst_dir = COMFY_DIR / "models" / sub
            if dst_dir.is_symlink():
                dst_dir.unlink()
            dst_dir.mkdir(parents=True, exist_ok=True)
        for sub, src in drive_files:
            dst = COMFY_DIR / "models" / sub / src.name
            if dst.exists() and dst.stat().st_size == src.stat().st_size:
                log(f"  [ssd-cached] {dst.name}")
            else:
                log(f"  [ssd-copy] {src.name}...")
                shutil.copy2(src, dst)
    else:
        log("[models] symlinking ComfyUI/models/* to Drive cache...")
        for sub in MODEL_SUBDIRS:
            local_dir = COMFY_DIR / "models" / sub
            drive_dir = DRIVE_MODELS / sub
            if local_dir.is_symlink():
                local_dir.unlink()
            elif local_dir.exists():
                shutil.rmtree(local_dir)
            local_dir.symlink_to(drive_dir)


def ensure_comfy_server(vram_flag: str) -> None:
    try:
        r = requests.get(f"{COMFY_URL}/system_stats", timeout=2)
        if r.status_code == 200:
            log("[comfy] reusing already-running ComfyUI server.")
            return
    except Exception:
        pass

    subprocess.run(["pkill", "-f", "ComfyUI/main.py"], check=False)
    time.sleep(1)
    cmd = ["python3", str(COMFY_DIR / "main.py"), "--listen", "127.0.0.1", "--port", "8188"]
    if vram_flag:
        cmd.append(vram_flag)

    log(f"[comfy] starting server: {' '.join(cmd)}")
    proc = subprocess.Popen(
        cmd,
        stdout=open(COMFY_LOG, "w"),
        stderr=subprocess.STDOUT,
        cwd=str(COMFY_DIR),
    )
    for _ in range(90):
        try:
            r = requests.get(f"{COMFY_URL}/system_stats", timeout=2)
            if r.status_code == 200:
                log("[comfy] server healthy.")
                return
        except Exception:
            pass
        if proc.poll() is not None:
            break
        time.sleep(1)

    tail = COMFY_LOG.read_text(errors="ignore").splitlines()[-50:] if COMFY_LOG.exists() else []
    raise RuntimeError("ComfyUI failed to start:\n" + "\n".join(tail))


def latest_comfy_progress() -> str:
    try:
        raw = COMFY_LOG.read_bytes()[-4096:].decode("utf-8", errors="ignore")
        parts = [p.strip() for p in raw.replace("\r", "\n").splitlines() if p.strip()]
        for line in reversed(parts):
            if any(tok in line for tok in ("it/s", "s/it", "%|", "Loading", "Prompt executed", "Executing")):
                return line[-110:]
        return parts[-1][-110:] if parts else ""
    except Exception:
        return ""


def submit_and_wait(prompt_graph: dict, poll_sec: float = 3.0) -> dict:
    resp = requests.post(f"{COMFY_URL}/prompt", json={"prompt": prompt_graph}, timeout=30)
    if resp.status_code != 200:
        raise RuntimeError(f"ComfyUI rejected prompt ({resp.status_code}): {resp.text}")
    prompt_id = resp.json()["prompt_id"]
    log(f"[render] queued prompt_id={prompt_id}")

    t0 = time.time()
    last_log = 0.0
    conn_errors = 0
    while True:
        try:
            hist_resp = requests.get(f"{COMFY_URL}/history/{prompt_id}", timeout=15)
            hist_resp.raise_for_status()
            conn_errors = 0
        except requests.RequestException as exc:
            conn_errors += 1
            if conn_errors >= 3:
                tail = COMFY_LOG.read_text(errors="ignore").splitlines()[-60:] if COMFY_LOG.exists() else []
                raise RuntimeError(
                    f"Lost connection to ComfyUI ({exc}). Last 60 log lines:\n" + "\n".join(tail)
                ) from exc
            time.sleep(poll_sec)
            continue

        hist = hist_resp.json()
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                tail = COMFY_LOG.read_text(errors="ignore").splitlines()[-60:] if COMFY_LOG.exists() else []
                raise RuntimeError(
                    f"ComfyUI node error: {json.dumps(status, indent=2)}\n" + "\n".join(tail)
                )
            if status.get("completed", False) or entry.get("outputs"):
                elapsed = round(time.time() - t0, 2)
                log(f"[render] completed in {elapsed:.1f}s")
                return {"prompt_id": prompt_id, "elapsed_sec": elapsed, "entry": entry}

        elapsed = time.time() - t0
        if elapsed - last_log >= 15:
            log(f"  ...{elapsed:5.0f}s | {latest_comfy_progress()}")
            last_log = elapsed
        time.sleep(poll_sec)


def find_saved_mp4(entry: dict) -> Path:
    out_root = COMFY_DIR / "output"
    for node_out in entry.get("outputs", {}).values():
        for key in ("videos", "gifs", "images"):
            for item in node_out.get(key, []):
                fname = item.get("filename", "")
                if fname.endswith(".mp4"):
                    cand = out_root / item.get("subfolder", "") / fname
                    if cand.exists():
                        return cand
    raise FileNotFoundError(f"No .mp4 found in ComfyUI outputs: {json.dumps(entry.get('outputs'))}")


def run_job(job: dict, profile: dict) -> dict:
    job_id = job["job_id"]
    engine = job.get("engine", "wan_animate_2_distill")
    comfy_in = COMFY_DIR / "input"
    ref_dir = comfy_in / "alisa_refs"
    reel_dir = comfy_in / "alisa_reels"
    ref_dir.mkdir(parents=True, exist_ok=True)
    reel_dir.mkdir(parents=True, exist_ok=True)

    # Copy uploaded preprocessed video into ComfyUI input
    uploaded_video = job.get("uploaded_video")
    staged_video_rel = None
    uploaded_video_path = None
    if uploaded_video:
        uploaded_video_path = JOB_DIR / uploaded_video
        if not uploaded_video_path.exists():
            raise FileNotFoundError(f"Uploaded video missing: {uploaded_video_path}")
        shutil.copy2(uploaded_video_path, reel_dir / uploaded_video_path.name)
        staged_video_rel = f"alisa_reels/{uploaded_video_path.name}"

    if engine == "minimax_h3":
        h3_w, h3_h = profile["h3_defaults"]
        width = align_dim_32(int(job.get("width") or h3_w))
        height = align_dim_32(int(job.get("height") or h3_h))
        ref_files = job.get("uploaded_references") or []
        staged_refs = []
        for rf in ref_files:
            p = JOB_DIR / rf
            shutil.copy2(p, ref_dir / p.name)
            staged_refs.append(f"alisa_refs/{p.name}")

        frame_length = align_h3_frame_length(float(job.get("duration_sec", 5.0)), fps=24.0)
        cfg = MiniMaxH3RecastJobConfig(
            job_id=job_id,
            reference_images=staged_refs,
            driving_video=staged_video_rel,
            prompt=job.get("prompt") or DEFAULT_ALISA_RECAST_PROMPT,
            width=width,
            height=height,
            length=frame_length,
            ref_image_size=job.get("ref_image_size", "match"),
            use_turbo_4step=bool(job.get("use_turbo_4step", True)),
            pass_video_audio=bool(job.get("keep_source_audio", True)),
            seed=int(job.get("seed", 104201)),
        )
        graph = build_minimax_h3_recast_prompt(cfg)
    else:
        wan_w, wan_h, cache_dev, cache_dtype = profile["wan_defaults"]
        width = align_dim_16(int(job.get("width") or wan_w))
        height = align_dim_16(int(job.get("height") or wan_h))
        ref_name = (job.get("uploaded_references") or [None])[0]
        if not ref_name:
            raise ValueError("Wan-Animate-2 requires an uploaded reference/keyframe image.")
        ref_src = JOB_DIR / ref_name
        shutil.copy2(ref_src, ref_dir / ref_src.name)

        cfg = WanAnimate2JobConfig(
            job_id=job_id,
            engine=engine,
            reference_image=f"alisa_refs/{ref_src.name}",
            driving_video=staged_video_rel or "",
            character_background_prompt=job.get("character_background_prompt") or DEFAULT_ALISA_APPEARANCE,
            motion_prompt=job.get("motion_prompt") or "A young woman smiling naturally with gentle gestures.",
            negative_prompt=job.get("negative_prompt") or DEFAULT_NEGATIVE_PROMPT,
            width=width,
            height=height,
            segment_length=int(job.get("segment_length", 81)),
            num_segments=int(job.get("num_segments", 1)),
            fps=float(job.get("target_fps", 16.0)),
            seed=int(job.get("seed", 104201)),
            cache_device=job.get("cache_device") or cache_dev,
            cache_dtype=job.get("cache_dtype") or cache_dtype,
            use_tiled_vae=bool(job.get("use_tiled_vae", True)),
            keep_source_audio=bool(job.get("keep_source_audio", True)),
        )
        graph = build_wan_animate2_prompt(cfg)

    out_local = JOB_DIR / "out" / job_id
    out_drive = DRIVE_OUTBOX / job_id
    out_local.mkdir(parents=True, exist_ok=True)
    out_drive.mkdir(parents=True, exist_ok=True)
    (out_local / f"{job_id}.workflow.json").write_text(json.dumps(graph, indent=2, ensure_ascii=False))

    res = submit_and_wait(graph)
    raw_mp4 = find_saved_mp4(res["entry"])
    final_mp4 = out_local / f"{job_id}.mp4"

    # For MiniMax H3 with exact source audio preservation, mux original crisp reel audio
    if engine == "minimax_h3" and job.get("keep_source_audio", True) and uploaded_video_path is not None:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(raw_mp4),
                "-i", str(uploaded_video_path),
                "-map", "0:v:0", "-map", "1:a:0?",
                "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest",
                str(final_mp4),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    else:
        shutil.copy2(raw_mp4, final_mp4)

    poster_jpg = out_local / f"{job_id}.poster.jpg"
    subprocess.run(
        ["ffmpeg", "-y", "-ss", "0.5", "-i", str(final_mp4), "-frames:v", "1", "-q:v", "2", str(poster_jpg)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    compare_mp4 = out_local / f"{job_id}.compare.mp4"
    if uploaded_video_path is not None:
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(uploaded_video_path),
                "-i", str(final_mp4),
                "-filter_complex", "[0:v][1:v]hstack=inputs=2[v]",
                "-map", "[v]", "-map", "1:a?",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p", "-shortest",
                str(compare_mp4),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    step1_desc = (job.get("step1_plan") or {}).get("video_description") or {}
    video_description = dict(step1_desc)
    if job.get("video_description"):
        video_description.update(job["video_description"])
    video_description.setdefault("aspect_ratio", "9:16")
    video_description.setdefault("has_audio", bool(job.get("keep_source_audio", True)))
    if job.get("duration_sec"):
        video_description.setdefault("duration_sec", round(float(job["duration_sec"]), 2))

    meta = {
        "schema_version": 1,
        "job_id": job_id,
        "status": "pending_review",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gpu": profile["gpu_name"],
        "elapsed_sec": res["elapsed_sec"],
        "engine": engine,
        "width": width,
        "height": height,
        "duration_sec": round(float(job.get("duration_sec", 0.0)), 2),
        "has_audio": bool(job.get("keep_source_audio", True)),
        "source_url": (job.get("source_fetch") or {}).get("url"),
        "video_description": video_description,
        "destinations": job.get("destinations", ["feed", "chat_stock"]),
        "instagram_auto_forward": bool(job.get("instagram_auto_forward", True)),
        "video_call_ref_candidate": bool(job.get("video_call_ref_candidate", False)),
        "tags": job.get("tags", []),
        "caption_draft": job.get("caption_draft", ""),
        "drive_outbox_dir": str(out_drive),
        "artifacts": {
            "video": final_mp4.name,
            "poster": poster_jpg.name,
            "compare": compare_mp4.name if compare_mp4.exists() else None,
        },
    }
    meta_path = out_local / f"{job_id}.meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    # Sync all outputs to Google Drive outbox
    for f in out_local.iterdir():
        if f.is_file():
            shutil.copy2(f, out_drive / f.name)

    log(f"[done] {job_id} saved to {out_local} and {out_drive}")
    return meta


def main() -> None:
    job_file = JOB_DIR / "job.json"
    if not job_file.exists():
        raise FileNotFoundError(f"Expected {job_file}")
    job = json.loads(job_file.read_text(encoding="utf-8"))
    engine = job.get("engine", "wan_animate_2_distill")

    profile = detect_gpu_profile()
    ensure_comfyui()
    ensure_models(engine, stage_to_ssd=bool(job.get("stage_to_ssd", True)))
    ensure_comfy_server(profile["vram_flag"])
    meta = run_job(job, profile)
    log("REMOTE_RESULT_JSON:" + json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
