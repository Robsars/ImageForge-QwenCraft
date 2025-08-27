import os
import gc
import time
from typing import Optional, Tuple
import torch
from PIL import Image
from diffusers import QwenImageEditPipeline

MODEL_ID = "Qwen/Qwen-Image-Edit"
LIGHTNING_LORA_REPO = "lightx2v/Qwen-Image-Lightning"
LIGHTNING_LORA_NAME = "Qwen-Image-Lightning-8steps-V1.1.safetensors"

_pipe: Optional[QwenImageEditPipeline] = None
_lora_loaded: bool = False

def log_defaults(msg: str, log):
    try:
        log(msg)
    except Exception:
        print(msg)

def get_device_and_dtype(force_cpu_only: bool = False) -> Tuple[str, torch.dtype]:
    """
    Decide target device and dtype based on availability and flags.
    """
    if force_cpu_only:
        return "cpu", torch.float32
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():  # macOS
        return "mps", torch.float16
    return "cpu", torch.float32

def apply_memory_savers(pipe: QwenImageEditPipeline, log) -> None:
    """
    Turn on memory- and VRAM-saving features where supported.
    """
    # Free any stale allocations first
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()

    # Attention/vae slicing + tiling
    try:
        pipe.enable_vae_slicing(); log_defaults("Enabled VAE slicing.", log)
    except Exception as e:
        log_defaults(f"VAE slicing not available: {e}", log)
    try:
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling(); log_defaults("Enabled VAE tiling.", log)
    except Exception as e:
        log_defaults(f"VAE tiling not available: {e}", log)
    try:
        pipe.enable_attention_slicing("max"); log_defaults("Enabled attention slicing.", log)
    except Exception as e:
        log_defaults(f"Attention slicing not available: {e}", log)

def pin_modules_to_cpu(pipe: QwenImageEditPipeline, log) -> None:
    """
    Move selected submodules to CPU to reduce GPU VRAM usage.
    """
    moved = []
    for attr in ["vae", "text_encoder", "image_encoder"]:
        if hasattr(pipe, attr):
            try:
                getattr(pipe, attr).to("cpu")
                moved.append(attr)
            except Exception as e:
                log_defaults(f"Could not move {attr} to CPU: {e}", log)
    if moved:
        log_defaults("Pinned to CPU: " + ", ".join(moved), log)

def selective_to_device(pipe: QwenImageEditPipeline, device: str, dtype: torch.dtype,
                        pin_cpu_modules: bool, log) -> QwenImageEditPipeline:
    """
    Place heavy modules on GPU while keeping memory-hungry/cached modules on CPU if requested.
    """
    # Always set dtype first
    pipe = pipe.to(dtype)
    # Try to move UNet to GPU (main compute)
    try:
        if hasattr(pipe, "unet") and device != "cpu":
            pipe.unet.to(device)
    except Exception as e:
        log_defaults(f"Could not move UNet to {device}: {e}", log)
    # Handle CPU-pinning
    if pin_cpu_modules:
        pin_modules_to_cpu(pipe, log)
    else:
        # If not pinning, try to move the whole pipeline to device (may be VRAM heavy)
        try:
            pipe.to(device)
        except Exception as e:
            log_defaults(f"Full move to {device} failed: {e}", log)
    return pipe

def load_pipeline(use_cpu_offload: bool, use_lightning_lora: bool,
                  pin_cpu_modules: bool, force_cpu_only: bool, log) -> QwenImageEditPipeline:
    """
    Create (or reuse) the pipeline with OOM-aware placement rules.
    """
    global _pipe, _lora_loaded

    device, dtype = get_device_and_dtype(force_cpu_only=force_cpu_only)
    log_defaults(f"Device: {device}, dtype: {dtype}", log)

    if _pipe is None:
        t0 = time.time()
        _pipe = QwenImageEditPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
        log_defaults(f"Loaded pipeline in {time.time()-t0:.2f}s", log)

    # Apply LoRA if needed
    if use_lightning_lora and not _lora_loaded:
        try:
            _pipe.load_lora_weights(LIGHTNING_LORA_REPO, weight_name=LIGHTNING_LORA_NAME)
            _lora_loaded = True
            log_defaults("Loaded Lightning LoRA weights.", log)
        except Exception as e:
            log_defaults(f"Failed to load Lightning LoRA: {e}", log)

    # Apply memory savers
    apply_memory_savers(_pipe, log)

    # Placement strategy
    if force_cpu_only:
        _pipe = _pipe.to("cpu", dtype=dtype)
        log_defaults("Force CPU mode: pipeline on CPU.", log)
        return _pipe

    if use_cpu_offload:
        # Let Accelerate handle module placement dynamically
        _pipe = _pipe.to(dtype)
        try:
            _pipe.enable_model_cpu_offload()
            log_defaults("Enabled model CPU offload.", log)
        except Exception as e1:
            try:
                _pipe.enable_sequential_cpu_offload()
                log_defaults("Enabled sequential CPU offload.", log)
            except Exception as e2:
                log_defaults(f"CPU offload unavailable: {e1} / {e2}", log)
        return _pipe

    # Pure CUDA (or MPS/CPU fallback) with optional CPU pinning
    _pipe = selective_to_device(_pipe, device=device, dtype=dtype, pin_cpu_modules=pin_cpu_modules, log=log)
    return _pipe

def downscale_if_needed(img: Image.Image, max_side: int):
    """
    Keep aspect ratio; shrink image so that max(width, height) <= max_side.
    """
    w, h = img.size
    if max(w, h) <= max_side:
        return img, f"No resize (original {w}x{h})."
    if w >= h:
        nw = max_side
        nh = int(h * (max_side / float(w)))
    else:
        nh = max_side
        nw = int(w * (max_side / float(h)))
    out = img.resize((nw, nh), Image.LANCZOS)
    return out, f"Resized from {w}x{h} to {nw}x{nh} (max_side={max_side})."

def edit_image(pil_image: Image.Image, prompt: str, negative_prompt: str, num_inference_steps: int,
               true_cfg_scale: float, seed: int, use_cpu_offload: bool, use_lightning_lora: bool,
               max_side_px: int, pin_cpu_modules: bool, force_cpu_only: bool, log):
    """
    Main entry used by the UI thread.
    """
    pipe = load_pipeline(use_cpu_offload, use_lightning_lora, pin_cpu_modules, force_cpu_only, log)

    # Lightning LoRA requires 8 steps
    if use_lightning_lora and int(num_inference_steps) != 8:
        log_defaults("Lightning LoRA is enabled — forcing steps to 8.", log)
        num_inference_steps = 8

    img, resize_info = downscale_if_needed(pil_image.convert("RGB"), int(max_side_px))
    log_defaults(resize_info, log)

    device, _ = get_device_and_dtype(force_cpu_only=force_cpu_only)
    # Create a device-aware generator; fall back to torch.seed() if seed < 0
    generator = torch.Generator(device=device).manual_seed(seed if isinstance(seed, int) and seed >= 0 else torch.seed())

    inputs = dict(
        image=img,
        prompt=prompt,
        negative_prompt=negative_prompt if negative_prompt else " ",
        num_inference_steps=int(num_inference_steps),
        true_cfg_scale=float(true_cfg_scale),
        generator=generator,
    )

    with torch.inference_mode():
        out = pipe(**inputs)
    return out.images[0]
