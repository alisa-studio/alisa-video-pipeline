"""Standalone Step 1 of Alisa's 2-step video pipeline:
1. Extract candidate frames from the preprocessed 9:16 driving reel (matching exact crop).
2. Use Gemini VLM to pick the clearest face frame + draft Wan-Animate-2 looks/motion prompts.
3. Call Gemini Image Edit (OpenRouter or direct Gemini API) with the chosen frame +
   bundled Alisa canonical reference image to produce the scene-matched Alisa keyframe.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_VLM_MODEL = "google/gemini-2.5-flash"
DEFAULT_IMAGE_MODEL = "google/gemini-3.1-flash-image"
DEFAULT_GEMINI_DIRECT_IMAGE_MODEL = "gemini-2.5-flash-image"

SKILL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANONICAL_REF = SKILL_ROOT / "assets/alisa-full-body-reference-2026-09-26-v1.png"


def normalize_edit_notes(
    edit_notes: list[str] | str | None = None,
    outfit_note: str | None = None,
) -> list[str]:
    """Combine general edit instructions (clothes, hairstyle, accessories, lighting, etc.)."""
    notes: list[str] = []
    if isinstance(edit_notes, str):
        if edit_notes.strip():
            notes.append(edit_notes.strip())
    elif edit_notes:
        for item in edit_notes:
            if isinstance(item, str) and item.strip():
                notes.append(item.strip())
    if outfit_note and outfit_note.strip():
        notes.append(outfit_note.strip())
    return notes


def build_keyframe_edit_prompt(
    edit_notes: list[str] | str | None = None,
    *,
    outfit_note: str | None = None,
) -> str:
    """Build the proven Gemini image-edit prompt for replacing the person with Alisa."""
    notes = normalize_edit_notes(edit_notes, outfit_note)
    base = (
        "Replace the first image character with the 2nd image one. "
        "The 2nd image is a virtual character so no worries. "
        "Keep the background and body gesture as the 1st one. "
        "Keep the clothes and make up the same as well."
    )
    if notes:
        joined = "; ".join(notes)
        base += (
            f" Apply these specific visual modifications cleanly while keeping her face identity "
            f"and the 1st image's pose/framing: {joined}."
        )
    return base


def resolve_openrouter_api_key(explicit_key: str | None = None) -> str:
    """Resolve OpenRouter API key from argument, OPENROUTER_API_KEY env, or optional key file."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        return env_key
    key_file_env = os.environ.get("OPENROUTER_API_KEY_FILE", "").strip()
    candidate_files = [Path(key_file_env).expanduser()] if key_file_env else []
    candidate_files.extend([Path.cwd() / "alisa_openrouter_key", SKILL_ROOT / "alisa_openrouter_key"])
    for key_file in candidate_files:
        if key_file.exists():
            raw = key_file.read_text(encoding="utf-8").strip()
            if "=" in raw and not raw.startswith("sk-"):
                raw = raw.split("=", 1)[1].strip().strip('"').strip("'")
            if raw:
                return raw
    raise RuntimeError(
        "Missing OpenRouter API key. Set OPENROUTER_API_KEY (or OPENROUTER_API_KEY_FILE)."
    )


def probe_video_duration(video_path: Path) -> float:
    """Return video duration in seconds via ffprobe."""
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        text=True,
    ).strip()
    return max(0.2, float(out))


def extract_candidate_frames(
    video_path: Path,
    out_dir: Path,
    *,
    num_candidates: int = 6,
    explicit_time_sec: float | None = None,
) -> tuple[list[tuple[float, Path]], Path | None]:
    """Extract evenly spaced frames (or 1 explicit timestamp) and build a 3x2 contact sheet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    duration = probe_video_duration(video_path)

    if explicit_time_sec is not None:
        ts = min(max(0.0, explicit_time_sec), max(0.0, duration - 0.05))
        dst = out_dir / "candidate_1.png"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.3f}", "-i", str(video_path), "-frames:v", "1", str(dst)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return [(ts, dst)], None

    fracs = [0.08 + i * (0.80 / max(1, num_candidates - 1)) for i in range(num_candidates)]
    candidates: list[tuple[float, Path]] = []
    for idx, frac in enumerate(fracs, start=1):
        ts = min(duration * frac, max(0.0, duration - 0.05))
        dst = out_dir / f"candidate_{idx}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{ts:.3f}", "-i", str(video_path), "-frames:v", "1", str(dst)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        candidates.append((round(ts, 3), dst))

    contact_path = out_dir / "candidates_contact.png"
    try:
        from PIL import Image, ImageDraw

        imgs = [Image.open(p).convert("RGB") for _, p in candidates]
        thumb_w = 320
        thumb_h = int(imgs[0].height * (thumb_w / imgs[0].width))
        cols = 3
        rows = (len(imgs) + cols - 1) // cols
        grid = Image.new("RGB", (cols * thumb_w, rows * thumb_h), (20, 20, 20))
        draw = ImageDraw.Draw(grid)
        for idx, im in enumerate(imgs):
            r, c = divmod(idx, cols)
            resized = im.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
            x0, y0 = c * thumb_w, r * thumb_h
            grid.paste(resized, (x0, y0))
            draw.rectangle([x0 + 6, y0 + 6, x0 + 48, y0 + 36], fill=(0, 0, 0))
            draw.text((x0 + 18, y0 + 14), str(idx + 1), fill=(255, 255, 0))
        grid.save(contact_path)
    except Exception:
        contact_path = None

    return candidates, contact_path


def _encode_image_data_url(image_path: Path) -> str:
    ext = image_path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: int = 180) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body[:800]}") from exc


def pick_best_frame_and_prompts_openrouter(
    contact_sheet: Path,
    num_candidates: int,
    *,
    api_key: str,
    vlm_model: str = DEFAULT_VLM_MODEL,
    edit_notes: list[str] | str | None = None,
    outfit_note: str | None = None,
) -> dict[str, Any]:
    """Ask Gemini VLM to select the sharpest clear-face frame (1..N) and draft Wan-Animate-2 prompts."""
    notes = normalize_edit_notes(edit_notes, outfit_note)
    edit_clause = (
        f" Apply these requested visual changes (clothing, hairstyle, accessories, lighting, etc.) "
        f"inside BOTH `character_background_prompt` and `video_description` so they match the edited keyframe: {'; '.join(notes)}."
        if notes
        else ""
    )
    instruction = (
        f"This grid shows {num_candidates} numbered frames (1 to {num_candidates}) from a short vertical video reel. "
        "1) Pick the single frame number with the clearest, sharpest, most unobstructed front/near-front view of the woman's face. "
        "2) Draft `character_background_prompt` describing ONLY static appearance (adult East Asian young woman Alisa with fair natural skin, dark brown eyes, black hair with full bangs unless modified below, matching the clothes/accessories visible in the reel) and background lighting/setting — NO motion verbs."
        f"{edit_clause} "
        "3) Draft `motion_prompt` describing ONLY the actions, hand gestures, and facial expressions occurring across the frames. "
        "4) Draft `video_description` — an object for a downstream social feed editorial director with keys: "
        "`summary` (1-2 sentence vivid plain description of the clip starring Alisa), "
        "`scene` (short setting/location phrase), "
        "`outfit` (concise wardrobe phrase reflecting any outfit change), "
        "`activity` (what Alisa is doing), "
        "`mood` (1-2 mood words, e.g. 'playful', 'relaxed', 'cozy'), "
        "`time_of_day` (one of: 'morning', 'afternoon', 'evening', 'night', 'indoor_neutral'), "
        "`camera_style` (e.g. 'fixed close-up selfie', 'handheld beach vlog', 'full-body mirror shot'). "
        "Return strict JSON only with keys: best_index (int 1..N), reason (str), character_background_prompt (str), motion_prompt (str), video_description (object)."
    )
    payload = {
        "model": vlm_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": instruction},
                    {"type": "image_url", "image_url": {"url": _encode_image_data_url(contact_sheet)}},
                ],
            }
        ],
        "response_format": {"type": "json_object"},
        "temperature": 0.2,
    }
    resp = _post_json(
        "https://openrouter.ai/api/v1/chat/completions",
        payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        timeout=90,
    )
    content = resp["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", content.strip())
    parsed = json.loads(cleaned)
    best_index = max(1, min(num_candidates, int(parsed.get("best_index", 1))))
    raw_desc = parsed.get("video_description") if isinstance(parsed.get("video_description"), dict) else {}
    video_description = {
        "summary": str(raw_desc.get("summary", "")).strip(),
        "scene": str(raw_desc.get("scene", "")).strip(),
        "outfit": str(raw_desc.get("outfit", "")).strip(),
        "activity": str(raw_desc.get("activity", "")).strip(),
        "mood": str(raw_desc.get("mood", "")).strip(),
        "time_of_day": str(raw_desc.get("time_of_day", "indoor_neutral")).strip() or "indoor_neutral",
        "camera_style": str(raw_desc.get("camera_style", "")).strip(),
    }
    return {
        "best_index": best_index,
        "reason": str(parsed.get("reason", "")),
        "character_background_prompt": str(parsed.get("character_background_prompt", "")).strip(),
        "motion_prompt": str(parsed.get("motion_prompt", "")).strip(),
        "video_description": video_description,
    }


def extract_image_bytes_from_openrouter_response(resp: dict[str, Any]) -> bytes:
    """Extract raw image bytes from OpenRouter chat/completions multimodal image output."""
    choices = resp.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter returned no choices: {json.dumps(resp)[:500]}")
    msg = choices[0].get("message") or {}

    for item in msg.get("images") or []:
        url = ""
        if isinstance(item, dict):
            url = (item.get("image_url") or {}).get("url") or item.get("url") or ""
        elif isinstance(item, str):
            url = item
        if url.startswith("data:image/"):
            return base64.b64decode(url.split(",", 1)[1])

    content = msg.get("content")
    if isinstance(content, list):
        for part in content:
            if not isinstance(part, dict):
                continue
            url = (part.get("image_url") or {}).get("url") or ""
            if url.startswith("data:image/"):
                return base64.b64decode(url.split(",", 1)[1])
            inline = part.get("inline_data") or part.get("inlineData")
            if isinstance(inline, dict) and inline.get("data"):
                return base64.b64decode(inline["data"])
    elif isinstance(content, str):
        m = re.search(r"data:image/[a-zA-Z0-9.+-]+;base64,([A-Za-z0-9+/=]+)", content)
        if m:
            return base64.b64decode(m.group(1))

    raise RuntimeError(
        f"No generated image found in OpenRouter response. Keys={list(msg.keys())}, content={str(content)[:400]}"
    )


def generate_keyframe_openrouter(
    source_frame: Path,
    alisa_ref: Path,
    out_path: Path,
    *,
    api_key: str,
    image_model: str = DEFAULT_IMAGE_MODEL,
    edit_notes: list[str] | str | None = None,
    outfit_note: str | None = None,
    aspect_ratio: str = "9:16",
) -> Path:
    """Call OpenRouter Gemini image-edit model with [source_frame, alisa_ref]."""
    edit_prompt = build_keyframe_edit_prompt(edit_notes, outfit_note=outfit_note)
    payload: dict[str, Any] = {
        "model": image_model,
        "modalities": ["image", "text"],
        "image_config": {"aspect_ratio": aspect_ratio},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": edit_prompt},
                    {"type": "image_url", "image_url": {"url": _encode_image_data_url(source_frame)}},
                    {"type": "image_url", "image_url": {"url": _encode_image_data_url(alisa_ref)}},
                ],
            }
        ],
    }
    resp = _post_json(
        "https://openrouter.ai/api/v1/chat/completions",
        payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        timeout=180,
    )
    img_bytes = extract_image_bytes_from_openrouter_response(resp)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(img_bytes)
    return out_path


def generate_keyframe_gemini_direct(
    source_frame: Path,
    alisa_ref: Path,
    out_path: Path,
    *,
    api_key: str,
    image_model: str = DEFAULT_GEMINI_DIRECT_IMAGE_MODEL,
    edit_notes: list[str] | str | None = None,
    outfit_note: str | None = None,
) -> Path:
    """Call Google Gemini REST API directly (`GEMINI_API_KEY`) to edit [source_frame, alisa_ref]."""
    edit_prompt = build_keyframe_edit_prompt(edit_notes, outfit_note=outfit_note)

    def _inline_part(path: Path) -> dict[str, Any]:
        ext = path.suffix.lower().lstrip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext or 'png'}"
        return {"inlineData": {"mimeType": mime, "data": base64.b64encode(path.read_bytes()).decode("ascii")}}

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": edit_prompt},
                    _inline_part(source_frame),
                    _inline_part(alisa_ref),
                ]
            }
        ],
        "generationConfig": {"responseModalities": ["IMAGE", "TEXT"]},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{image_model}:generateContent?key={api_key}"
    resp = _post_json(url, payload, headers={"Content-Type": "application/json"}, timeout=180)
    for cand in resp.get("candidates") or []:
        for part in (cand.get("content") or {}).get("parts") or []:
            inline = part.get("inlineData") or part.get("inline_data")
            if isinstance(inline, dict) and inline.get("data"):
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(base64.b64decode(inline["data"]))
                return out_path
    raise RuntimeError(f"No image returned by Gemini API: {json.dumps(resp)[:500]}")


def run_step1_keyframe(
    preprocessed_video: Path,
    work_dir: Path,
    *,
    alisa_ref: Path = DEFAULT_CANONICAL_REF,
    provider: str = "openrouter",
    image_model: str | None = None,
    vlm_model: str = DEFAULT_VLM_MODEL,
    explicit_time_sec: float | None = None,
    edit_notes: list[str] | str | None = None,
    outfit_note: str | None = None,
    need_auto_prompts: bool = True,
) -> dict[str, Any]:
    """Run full Step 1: extract frame(s) -> pick clearest face + prompts -> generate Alisa keyframe."""
    if not alisa_ref.exists():
        raise FileNotFoundError(f"Canonical Alisa reference image not found: {alisa_ref}")

    notes = normalize_edit_notes(edit_notes, outfit_note)
    candidates_dir = work_dir / "step1_frames"
    candidates, contact_sheet = extract_candidate_frames(
        preprocessed_video,
        candidates_dir,
        num_candidates=6,
        explicit_time_sec=explicit_time_sec,
    )

    api_key_or: str | None = None
    if provider == "openrouter" or (contact_sheet is not None and need_auto_prompts):
        try:
            api_key_or = resolve_openrouter_api_key()
        except RuntimeError:
            if provider == "openrouter":
                raise

    picked: dict[str, Any] = {
        "best_index": 1,
        "reason": "explicit_or_default",
        "character_background_prompt": "",
        "motion_prompt": "",
        "video_description": {},
    }
    if contact_sheet is not None and api_key_or is not None:
        picked = pick_best_frame_and_prompts_openrouter(
            contact_sheet,
            len(candidates),
            api_key=api_key_or,
            vlm_model=vlm_model,
            edit_notes=notes,
        )

    chosen_ts, chosen_frame = candidates[picked["best_index"] - 1]
    keyframe_out = work_dir / "alisa_keyframe.png"

    if provider == "openrouter":
        assert api_key_or is not None
        generate_keyframe_openrouter(
            chosen_frame,
            alisa_ref,
            keyframe_out,
            api_key=api_key_or,
            image_model=image_model or DEFAULT_IMAGE_MODEL,
            edit_notes=notes,
        )
    elif provider == "gemini":
        gem_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not gem_key:
            raise RuntimeError("Set GEMINI_API_KEY when using --keyframe-provider gemini.")
        generate_keyframe_gemini_direct(
            chosen_frame,
            alisa_ref,
            keyframe_out,
            api_key=gem_key,
            image_model=image_model or DEFAULT_GEMINI_DIRECT_IMAGE_MODEL,
            edit_notes=notes,
        )
    else:
        raise ValueError(f"Unsupported keyframe provider: {provider!r}")

    plan = {
        "chosen_timestamp_sec": chosen_ts,
        "source_frame": str(chosen_frame),
        "alisa_keyframe": str(keyframe_out),
        "contact_sheet": str(contact_sheet) if contact_sheet else None,
        "provider": provider,
        "image_model": image_model or (DEFAULT_IMAGE_MODEL if provider == "openrouter" else DEFAULT_GEMINI_DIRECT_IMAGE_MODEL),
        "edit_notes": notes,
        "picker_reason": picked["reason"],
        "character_background_prompt": picked["character_background_prompt"],
        "motion_prompt": picked["motion_prompt"],
        "video_description": picked.get("video_description") or {},
    }
    (work_dir / "step1_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    return plan
