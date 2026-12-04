"""ComfyUI Prompt API workflow builder for Alisa's MiniMax H3 Ref2VA Recast pipeline.

All node IDs, dotted Autogrow input keys (`ref_images.ref_image_0`,
`ref_videos.ref_video_0`, `ref_video_audios.ref_video_audio_0`), frame-length math
(`5 + 17*k` at 24 fps), and Hugging Face weight filenames are verified against
`Comfy-Org/ComfyUI` master (`comfy_extras/nodes_minimax_h3.py`) and
`Comfy-Org/MiniMax-H3` on Hugging Face.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_H3_MODELS = {
    "unet_ref2va": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "clip_qwen3vl": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video_vae": "minimax_h3_video_vae_int8_convrot.safetensors",
    "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
    "turbo_4step_lora": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
}

H3_HF_MODEL_SPECS = [
    {
        "repo_id": "Comfy-Org/MiniMax-H3",
        "filename": "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
        "local_subdir": "diffusion_models",
        "size_gb": 20.97,
    },
    {
        "repo_id": "Comfy-Org/MiniMax-H3",
        "filename": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
        "local_subdir": "text_encoders",
        "size_gb": 15.69,
    },
    {
        "repo_id": "Comfy-Org/MiniMax-H3",
        "filename": "vae/minimax_h3_video_vae_int8_convrot.safetensors",
        "local_subdir": "vae",
        "size_gb": 2.81,
    },
    {
        "repo_id": "Comfy-Org/MiniMax-H3",
        "filename": "vae/minimax_h3_audio_vae_fp32.safetensors",
        "local_subdir": "vae",
        "size_gb": 0.61,
    },
    {
        "repo_id": "Comfy-Org/MiniMax-H3",
        "filename": "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
        "local_subdir": "loras",
        "size_gb": 1.96,
    },
]

DEFAULT_ALISA_RECAST_PROMPT = (
    "Recreate <Video 1> preserving its exact handheld camera movement, framing, "
    "camera tilt, background scenery, lighting, color palette, outfit, body movement, "
    "hand gestures, expressions, and timing. Replace only the woman in <Video 1> with "
    "the adult East Asian young woman Alisa shown in <Picture 1> and <Picture 2>: same "
    "recognizable face, fair natural skin, dark brown eyes, and long straight black hair "
    "with full bangs. Keep the natural live-action smartphone reel aesthetic, seamless "
    "environmental lighting on her face and hair, stable facial identity across every "
    "frame, natural anatomy and hands. Remove any captions, subtitles, logos, or "
    "watermarks and reconstruct the natural background behind them."
)


def align_dim_32(value: int) -> int:
    """Round pixel dimension to nearest positive multiple of 32 (required by MiniMax H3)."""
    return max(32, int(round(value / 32.0)) * 32)


def align_h3_frame_length(duration_sec: float, fps: float = 24.0) -> int:
    """Compute a valid MiniMax H3 frame count (5 + 17*k at 24 fps, e.g. 124 ~= 5.17s)."""
    base = max(5, int(round(duration_sec * fps)))
    return base + (5 - (base % 17)) % 17


def build_h3_preprocess_ffmpeg_cmd(
    src_path: str,
    dst_path: str,
    *,
    width: int = 544,
    height: int = 960,
    trim_start_sec: float = 0.0,
    duration_sec: float = 5.2,
    keep_audio: bool = True,
) -> list[str]:
    """Prepare a 24 fps 9:16 driving reel clip matching MiniMax H3's native 24 fps rate."""
    vf = (
        f"fps=24,"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )
    cmd = ["ffmpeg", "-y"]
    if trim_start_sec > 0:
        cmd.extend(["-ss", f"{trim_start_sec:.3f}"])
    cmd.extend(["-i", src_path])
    if duration_sec > 0:
        cmd.extend(["-t", f"{duration_sec:.3f}"])
    cmd.extend(
        [
            "-vf",
            vf,
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
        ]
    )
    if keep_audio:
        cmd.extend(["-c:a", "aac", "-b:a", "128k", "-shortest"])
    else:
        cmd.append("-an")
    cmd.append(dst_path)
    return cmd


@dataclass
class MiniMaxH3RecastJobConfig:
    """Validated configuration for a single MiniMax H3 Ref2VA character recast job."""

    job_id: str
    reference_images: list[str]
    driving_video: str | None
    prompt: str = DEFAULT_ALISA_RECAST_PROMPT
    width: int = 544
    height: int = 960
    duration_sec: float = 5.0
    length: int | None = None
    ref_image_size: str = "match"
    use_turbo_4step: bool = True
    steps: int | None = None
    scheduler: str | None = None
    sampler_name: str = "res_multistep"
    turbo_lora_strength: float = 1.0
    pass_video_audio: bool = True
    seed: int = 104201
    output_prefix: str | None = None
    models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_H3_MODELS))

    def __post_init__(self) -> None:
        if not self.job_id or "/" in self.job_id or "\\" in self.job_id:
            raise ValueError(f"Invalid job_id: {self.job_id!r}")
        if not self.reference_images or len(self.reference_images) > 9:
            raise ValueError("reference_images must contain between 1 and 9 image paths")
        if self.width <= 0 or self.width % 32 != 0:
            raise ValueError(f"width must be a positive multiple of 32, got {self.width}")
        if self.height <= 0 or self.height % 32 != 0:
            raise ValueError(f"height must be a positive multiple of 32, got {self.height}")
        if self.ref_image_size not in ("match", "max"):
            raise ValueError(f"ref_image_size must be 'match' or 'max', got {self.ref_image_size!r}")
        if self.length is None:
            self.length = align_h3_frame_length(self.duration_sec, fps=24.0)
        elif self.length < 5 or (self.length - 5) % 17 != 0:
            raise ValueError(
                f"length must satisfy (length - 5) % 17 == 0 (e.g. 124, 141, 158), got {self.length}"
            )
        if self.steps is None:
            self.steps = 4 if self.use_turbo_4step else 20
        if self.scheduler is None:
            self.scheduler = "simple" if self.use_turbo_4step else "beta"
        if self.output_prefix is None:
            self.output_prefix = f"alisa_minimax_h3/{self.job_id}"


def build_minimax_h3_recast_prompt(config: MiniMaxH3RecastJobConfig) -> dict[str, dict[str, Any]]:
    """Build a verified ComfyUI Prompt API graph for MiniMax H3 Ref2VA character recast.

    Reference tag order follows `MiniMaxH3ReferenceToVideo`:
      - `<Picture 1>`, `<Picture 2>`, ... -> `config.reference_images`
      - `<Video 1>` (and `<Audio 1>` if `pass_video_audio=True`) -> `config.driving_video`
    """
    prompt: dict[str, dict[str, Any]] = {}

    # 1. Core model loaders
    prompt["1"] = {
        "class_type": "UNETLoader",
        "inputs": {
            "unet_name": config.models["unet_ref2va"],
            "weight_dtype": "default",
        },
    }
    prompt["2"] = {
        "class_type": "CLIPLoader",
        "inputs": {
            "clip_name": config.models["clip_qwen3vl"],
            "type": "minimax",
            "device": "default",
        },
    }
    prompt["3"] = {
        "class_type": "VAELoader",
        "inputs": {
            "vae_name": config.models["video_vae"],
        },
    }
    prompt["4"] = {
        "class_type": "VAELoader",
        "inputs": {
            "vae_name": config.models["audio_vae"],
        },
    }

    # Optional 4-step Turbo LoRA
    model_ref: list[Any] = ["1", 0]
    if config.use_turbo_4step:
        prompt["5"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": config.models["turbo_4step_lora"],
                "strength_model": config.turbo_lora_strength,
            },
        }
        model_ref = ["5", 0]

    # 2. Load reference images (<Picture 1>, <Picture 2>, ...)
    ref_inputs: dict[str, Any] = {
        "clip": ["2", 0],
        "vae": ["3", 0],
        "audio_vae": ["4", 0],
        "prompt": config.prompt,
        "width": config.width,
        "height": config.height,
        "length": config.length,
        "ref_image_size": config.ref_image_size,
    }
    for idx, img_path in enumerate(config.reference_images):
        node_id = str(10 + idx)
        prompt[node_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": img_path},
        }
        ref_inputs[f"ref_images.ref_image_{idx}"] = [node_id, 0]

    # 3. Optional driving reel video (<Video 1> + optional <Audio 1>)
    if config.driving_video is not None:
        prompt["20"] = {
            "class_type": "LoadVideo",
            "inputs": {"file": config.driving_video},
        }
        prompt["21"] = {
            "class_type": "GetVideoComponents",
            "inputs": {"video": ["20", 0]},
        }
        ref_inputs["ref_videos.ref_video_0"] = ["21", 0]
        if config.pass_video_audio:
            ref_inputs["ref_video_audios.ref_video_audio_0"] = ["21", 1]

    # 4. MiniMax H3 omni-modal reference conditioning + empty AV latent
    prompt["30"] = {
        "class_type": "MiniMaxH3ReferenceToVideo",
        "inputs": ref_inputs,
    }

    # 5. Sampling (BasicGuider + SamplerCustomAdvanced)
    prompt["40"] = {
        "class_type": "RandomNoise",
        "inputs": {
            "noise_seed": config.seed,
        },
    }
    prompt["41"] = {
        "class_type": "KSamplerSelect",
        "inputs": {
            "sampler_name": config.sampler_name,
        },
    }
    prompt["42"] = {
        "class_type": "BasicScheduler",
        "inputs": {
            "model": model_ref,
            "scheduler": config.scheduler,
            "steps": config.steps,
            "denoise": 1.0,
        },
    }
    prompt["43"] = {
        "class_type": "BasicGuider",
        "inputs": {
            "model": model_ref,
            "conditioning": ["30", 0],
        },
    }
    prompt["44"] = {
        "class_type": "SamplerCustomAdvanced",
        "inputs": {
            "noise": ["40", 0],
            "guider": ["43", 0],
            "sampler": ["41", 0],
            "sigmas": ["42", 0],
            "latent_image": ["30", 1],
        },
    }

    # 6. Joint video + audio VAE decode & mux
    prompt["50"] = {
        "class_type": "VAEDecode",
        "inputs": {
            "samples": ["44", 0],
            "vae": ["3", 0],
        },
    }
    prompt["51"] = {
        "class_type": "VAEDecodeAudio",
        "inputs": {
            "samples": ["44", 0],
            "vae": ["4", 0],
        },
    }
    prompt["60"] = {
        "class_type": "CreateVideo",
        "inputs": {
            "images": ["50", 0],
            "audio": ["51", 0],
            "fps": 24,
            "bit_depth": 8,
        },
    }
    prompt["61"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["60", 0],
            "filename_prefix": config.output_prefix,
            "format": "mp4",
            "codec": "h264",
        },
    }

    return prompt
