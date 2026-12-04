"""ComfyUI Prompt API workflow builder for Alisa's Stage-1 Wan-Animate-2 pipeline.

All node IDs, input field names, and default model filenames are verified against
Comfy-Org/ComfyUI master (`nodes_wan.py`, `nodes_video.py`, `nodes_custom_sampler.py`)
and `Comfy-Org/Wan-Animate-2` on Hugging Face.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

DEFAULT_MODELS = {
    "unet_distill": "wan_animate_2_distill_int8_convrot.safetensors",
    "unet_base": "wan_animate_2_int8_convrot.safetensors",
    "clip": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
    "clip_vision": "clip_vision_h.safetensors",
    "vae": "Wan2_1_VAE_bf16.safetensors",
}

DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

DEFAULT_ALISA_APPEARANCE = (
    "Character appearance description: Adult East Asian young woman named Alisa, "
    "recognizable delicate face, fair natural skin, dark brown eyes, long straight "
    "black hair with full bangs, wearing a fitted charcoal grey short-sleeve t-shirt, "
    "blue denim shorts, and white sneakers, natural candid photorealistic live-action look."
)

HF_MODEL_SPECS = [
    {
        "repo_id": "Comfy-Org/Wan-Animate-2",
        "filename": "diffusion_models/wan_animate_2_distill_int8_convrot.safetensors",
        "local_subdir": "diffusion_models",
        "size_gb": 16.65,
        "required_for": ["wan_animate_2_distill"],
    },
    {
        "repo_id": "Comfy-Org/Wan-Animate-2",
        "filename": "diffusion_models/wan_animate_2_int8_convrot.safetensors",
        "local_subdir": "diffusion_models",
        "size_gb": 16.65,
        "required_for": ["wan_animate_2_base"],
    },
    {
        "repo_id": "Comfy-Org/Wan-Animate-2",
        "filename": "text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors",
        "local_subdir": "text_encoders",
        "size_gb": 6.74,
        "required_for": ["wan_animate_2_distill", "wan_animate_2_base"],
    },
    {
        "repo_id": "Comfy-Org/Wan-Animate-2",
        "filename": "clip_vision/clip_vision_h.safetensors",
        "local_subdir": "clip_vision",
        "size_gb": 1.26,
        "required_for": ["wan_animate_2_distill", "wan_animate_2_base"],
    },
    {
        "repo_id": "Comfy-Org/Wan-Animate-2",
        "filename": "vae/Wan2_1_VAE_bf16.safetensors",
        "local_subdir": "vae",
        "size_gb": 0.25,
        "required_for": ["wan_animate_2_distill", "wan_animate_2_base"],
    },
]


@dataclass
class WanAnimate2JobConfig:
    """Validated configuration for a single Wan-Animate-2 render job."""

    job_id: str
    reference_image: str
    driving_video: str
    character_background_prompt: str
    motion_prompt: str
    engine: str = "wan_animate_2_distill"
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    width: int = 480
    height: int = 848
    segment_length: int = 81
    num_segments: int = 1
    fps: float = 16.0
    seed: int = 42
    steps: int | None = None
    cfg: float | None = None
    shift: float = 5.0
    pose_strength: float = 1.0
    pose_start_percent: float = 0.0
    pose_end_percent: float = 1.0
    reference_image_strength: float = 1.0
    cache_device: str = "cpu"
    cache_dtype: str = "int8"
    use_tiled_vae: bool = True
    keep_source_audio: bool = True
    output_prefix: str | None = None
    models: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_MODELS))

    def __post_init__(self) -> None:
        if not self.job_id or "/" in self.job_id or "\\" in self.job_id:
            raise ValueError(f"Invalid job_id: {self.job_id!r}")
        if self.engine not in ("wan_animate_2_distill", "wan_animate_2_base"):
            raise ValueError(
                f"Unsupported engine {self.engine!r}; expected 'wan_animate_2_distill' or 'wan_animate_2_base'"
            )
        if self.width <= 0 or self.width % 16 != 0:
            raise ValueError(f"width must be a positive multiple of 16, got {self.width}")
        if self.height <= 0 or self.height % 16 != 0:
            raise ValueError(f"height must be a positive multiple of 16, got {self.height}")
        if self.segment_length < 5 or (self.segment_length - 1) % 4 != 0:
            raise ValueError(
                f"segment_length must satisfy (length - 1) % 4 == 0 (e.g. 49, 81), got {self.segment_length}"
            )
        if self.num_segments < 1 or self.num_segments > 6:
            raise ValueError(f"num_segments must be between 1 and 6, got {self.num_segments}")
        if self.cache_device not in ("cpu", "gpu"):
            raise ValueError(f"cache_device must be 'cpu' or 'gpu', got {self.cache_device!r}")
        if self.cache_dtype not in ("default", "int8", "int4"):
            raise ValueError(f"cache_dtype must be 'default', 'int8', or 'int4', got {self.cache_dtype!r}")
        if self.steps is None:
            self.steps = 10 if self.engine == "wan_animate_2_distill" else 20
        if self.cfg is None:
            self.cfg = 1.0 if self.engine == "wan_animate_2_distill" else 3.5
        if self.output_prefix is None:
            self.output_prefix = f"alisa_wan2/{self.job_id}"


def align_dim_16(value: int) -> int:
    """Round a pixel dimension to the nearest positive multiple of 16."""
    aligned = max(16, int(round(value / 16.0)) * 16)
    return aligned


def build_preprocess_ffmpeg_cmd(
    src_path: str,
    dst_path: str,
    *,
    width: int = 480,
    height: int = 848,
    target_fps: float = 16.0,
    trim_start_sec: float = 0.0,
    duration_sec: float | None = None,
    keep_audio: bool = True,
) -> list[str]:
    """Build an ffmpeg command that center-crops to target 9:16 size and resamples FPS.

    Wan-Animate-2 reads driving video frames 1:1 without resampling, so resampling the
    source reel to 16-24 fps upfront keeps playback speed natural while maximizing
    seconds per 81-frame window (81 frames @ 16 fps ~= 5.06 s).
    """
    vf = (
        f"fps={target_fps},"
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height}"
    )
    cmd = ["ffmpeg", "-y"]
    if trim_start_sec > 0:
        cmd.extend(["-ss", f"{trim_start_sec:.3f}"])
    cmd.extend(["-i", src_path])
    if duration_sec is not None and duration_sec > 0:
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


def build_wan_animate2_prompt(config: WanAnimate2JobConfig) -> dict[str, dict[str, Any]]:
    """Build a ComfyUI Prompt API graph for Wan-Animate-2 (single or multi-segment).

    Node IDs are deterministic strings so the generated workflow is easy to inspect,
    diff, and debug in ComfyUI logs.
    """
    unet_key = "unet_distill" if config.engine == "wan_animate_2_distill" else "unet_base"
    sampler_name = "lcm" if config.engine == "wan_animate_2_distill" else "euler"

    prompt: dict[str, dict[str, Any]] = {}

    # Shared model loaders
    prompt["1"] = {
        "class_type": "UNETLoader",
        "inputs": {
            "unet_name": config.models[unet_key],
            "weight_dtype": "default",
        },
    }
    prompt["2"] = {
        "class_type": "CLIPLoader",
        "inputs": {
            "clip_name": config.models["clip"],
            "type": "wan",
            "device": "default",
        },
    }
    prompt["3"] = {
        "class_type": "CLIPVisionLoader",
        "inputs": {
            "clip_name": config.models["clip_vision"],
        },
    }
    prompt["4"] = {
        "class_type": "VAELoader",
        "inputs": {
            "vae_name": config.models["vae"],
        },
    }

    # Shared media inputs
    prompt["10"] = {
        "class_type": "LoadImage",
        "inputs": {
            "image": config.reference_image,
        },
    }
    prompt["11"] = {
        "class_type": "LoadVideo",
        "inputs": {
            "file": config.driving_video,
        },
    }
    prompt["12"] = {
        "class_type": "GetVideoComponents",
        "inputs": {
            "video": ["11", 0],
        },
    }

    # Scale both driving frames and reference image to exact target multiples of 16
    prompt["13"] = {
        "class_type": "ImageScale",
        "inputs": {
            "image": ["12", 0],
            "upscale_method": "area",
            "width": config.width,
            "height": config.height,
            "crop": "center",
        },
    }
    prompt["14"] = {
        "class_type": "ImageScale",
        "inputs": {
            "image": ["10", 0],
            "upscale_method": "area",
            "width": config.width,
            "height": config.height,
            "crop": "center",
        },
    }

    # CLIP Vision encodings (reference identity + first frame of driving video)
    prompt["15"] = {
        "class_type": "CLIPVisionEncode",
        "inputs": {
            "clip_vision": ["3", 0],
            "image": ["14", 0],
            "crop": "none",
        },
    }
    prompt["16"] = {
        "class_type": "ImageFromBatch",
        "inputs": {
            "image": ["13", 0],
            "batch_index": 0,
            "length": 1,
        },
    }
    prompt["17"] = {
        "class_type": "CLIPVisionEncode",
        "inputs": {
            "clip_vision": ["3", 0],
            "image": ["16", 0],
            "crop": "none",
        },
    }

    # Text conditioning (looks/background vs. pose/motion vs. negative)
    prompt["20"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": ["2", 0],
            "text": config.character_background_prompt,
        },
    }
    prompt["21"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": ["2", 0],
            "text": config.negative_prompt,
        },
    }
    prompt["22"] = {
        "class_type": "CLIPTextEncode",
        "inputs": {
            "clip": ["2", 0],
            "text": config.motion_prompt,
        },
    }

    # Pose branch activation cache + flow shift + sampler selection
    prompt["30"] = {
        "class_type": "WanAnimate2Cache",
        "inputs": {
            "model": ["1", 0],
            "device": config.cache_device,
            "dtype": config.cache_dtype,
        },
    }
    prompt["31"] = {
        "class_type": "ModelSamplingSD3",
        "inputs": {
            "model": ["30", 0],
            "shift": config.shift,
        },
    }
    prompt["32"] = {
        "class_type": "KSamplerSelect",
        "inputs": {
            "sampler_name": sampler_name,
        },
    }
    prompt["33"] = {
        "class_type": "BasicScheduler",
        "inputs": {
            "model": ["30", 0],
            "scheduler": "simple",
            "steps": config.steps,
            "denoise": 1.0,
        },
    }

    # One or more chained 81-frame generation segments
    prev_decoded_ref: list[Any] | None = None
    prev_offset_ref: list[Any] | int = 0
    accumulated_images_ref: list[Any] | None = None

    for seg_idx in range(config.num_segments):
        base = 100 + seg_idx * 20
        cond_id = str(base)
        samp_id = str(base + 1)
        trim_id = str(base + 2)
        dec_id = str(base + 3)
        drop_overlap_id = str(base + 4)
        concat_id = str(base + 5)

        cond_inputs: dict[str, Any] = {
            "positive": ["20", 0],
            "negative": ["21", 0],
            "vae": ["4", 0],
            "width": config.width,
            "height": config.height,
            "length": config.segment_length,
            "batch_size": 1,
            "reference_image": ["14", 0],
            "pose_video": ["13", 0],
            "clip_vision_output": ["15", 0],
            "positive_pose": ["22", 0],
            "clip_vision_output_pose": ["17", 0],
            "video_frame_offset": prev_offset_ref,
            "pose_strength": config.pose_strength,
            "pose_start_percent": config.pose_start_percent,
            "pose_end_percent": config.pose_end_percent,
            "reference_image_strength": config.reference_image_strength,
        }
        if prev_decoded_ref is not None:
            cond_inputs["continue_motion"] = prev_decoded_ref

        prompt[cond_id] = {
            "class_type": "WanAnimate2ToVideo",
            "inputs": cond_inputs,
        }
        prompt[samp_id] = {
            "class_type": "SamplerCustom",
            "inputs": {
                "model": ["31", 0],
                "add_noise": True,
                "noise_seed": config.seed + seg_idx,
                "cfg": config.cfg,
                "positive": [cond_id, 0],
                "negative": [cond_id, 1],
                "sampler": ["32", 0],
                "sigmas": ["33", 0],
                "latent_image": [cond_id, 2],
            },
        }
        prompt[trim_id] = {
            "class_type": "TrimVideoLatent",
            "inputs": {
                "samples": [samp_id, 0],
                "trim_amount": [cond_id, 3],
            },
        }
        if config.use_tiled_vae:
            prompt[dec_id] = {
                "class_type": "VAEDecodeTiled",
                "inputs": {
                    "samples": [trim_id, 0],
                    "vae": ["4", 0],
                    "tile_size": 512,
                    "overlap": 64,
                    "temporal_size": 64,
                    "temporal_overlap": 8,
                },
            }
        else:
            prompt[dec_id] = {
                "class_type": "VAEDecode",
                "inputs": {
                    "samples": [trim_id, 0],
                    "vae": ["4", 0],
                },
            }

        prev_decoded_ref = [dec_id, 0]
        prev_offset_ref = [cond_id, 5]

        if accumulated_images_ref is None:
            accumulated_images_ref = [dec_id, 0]
        else:
            # Drop the 1 overlapping continue_motion anchor frame before concatenating.
            prompt[drop_overlap_id] = {
                "class_type": "ImageFromBatch",
                "inputs": {
                    "image": [dec_id, 0],
                    "batch_index": 1,
                    "length": 4096,
                },
            }
            prompt[concat_id] = {
                "class_type": "ImageBatch",
                "inputs": {
                    "image1": accumulated_images_ref,
                    "image2": [drop_overlap_id, 0],
                },
            }
            accumulated_images_ref = [concat_id, 0]

    assert accumulated_images_ref is not None

    create_inputs: dict[str, Any] = {
        "images": accumulated_images_ref,
        "fps": config.fps,
        "bit_depth": 8,
    }
    if config.keep_source_audio:
        create_inputs["audio"] = ["12", 1]

    prompt["900"] = {
        "class_type": "CreateVideo",
        "inputs": create_inputs,
    }
    prompt["901"] = {
        "class_type": "SaveVideo",
        "inputs": {
            "video": ["900", 0],
            "filename_prefix": config.output_prefix,
            "format": "mp4",
            "codec": "h264",
        },
    }

    return prompt
