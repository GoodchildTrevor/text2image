import asyncio
import os
import uuid
import pathlib
from io import BytesIO
import time
import torch
from functools import lru_cache
from diffusers import FluxPipeline
from PIL import Image
import logging
from typing import Optional

from app.providers import PROVIDERS
from app.config import DEFAULT_MAX_STORED_IMAGES
from app.sizing import resolve_and_validate_size

logger = logging.getLogger(__name__)

_inference_lock = asyncio.Lock()

LOCAL_MODEL_ID = os.getenv("LOCAL_MODEL", "black-forest-labs/FLUX.1-schnell")
_LOCAL_DEFAULT_STEPS = int(os.getenv("FLUX_DEFAULT_STEPS") or "4")
_LOCAL_DEFAULT_GUIDANCE = float(os.getenv("FLUX_DEFAULT_GUIDANCE") or "1.0")

IMAGES_DIR = pathlib.Path("/app/static/images")
IMAGES_DIR.mkdir(parents=True, exist_ok=True)
PUBLIC_BASE_URL = os.getenv("IMGEN_PUBLIC_URL", "http://imgen:8010")

# Tiers the local pipeline serves. 2K/4K are intentionally absent: the direct
# endpoint caps local output at 1024px, and FLUX at 4096x4096 exhausts VRAM.
_RESOLUTION_TO_PIXELS: dict[str, tuple[int, int]] = {
    "512": (512, 512),
    "1K":  (1024, 1024),
}


def _enforce_retention(directory: pathlib.Path, max_images: int) -> None:
    """Remove oldest generated PNGs beyond the configured retention limit."""
    if max_images < 1:
        return
    files = sorted(
        (f for f in directory.iterdir() if f.is_file() and f.suffix.lower() == ".png"),
        key=lambda f: f.stat().st_mtime,
        reverse=True,
    )
    for old_file in files[max_images:]:
        try:
            old_file.unlink()
        except OSError:
            logger.warning("Could not remove retained image %s", old_file)


def save_image_bytes(img_bytes: bytes) -> str:
    """Save PNG bytes to /app/static/images and return public URL.

    :param img_bytes: Raw PNG image bytes.
    :returns: Public URL like ``https://owui.aeonflask.ru/images/abc123.png``.
    """
    if not PUBLIC_BASE_URL:
        logger.warning(
            "IMGEN_PUBLIC_URL is empty - generated image URLs will be relative "
            "and likely broken for external clients"
        )
    fname = f"{uuid.uuid4().hex}.png"
    (IMAGES_DIR / fname).write_bytes(img_bytes)
    _enforce_retention(IMAGES_DIR, DEFAULT_MAX_STORED_IMAGES)
    url = f"{PUBLIC_BASE_URL}/images/{fname}"
    logger.info("save_image_bytes: wrote %s (%d bytes) -> %s", fname, len(img_bytes), url)
    return url


def load_local_image(image_id: str) -> bytes:
    """Read a previously generated image directly from local disk by its
    filename, instead of forcing the caller to download it over HTTP and
    re-upload it as multipart bytes.

    Accepts either a bare filename (``"abc123.png"``, as produced by
    :func:`save_image_bytes`) or a full URL ending in that filename
    (``".../images/abc123.png"``) — only the basename is used, so callers
    don't need to strip the host themselves.

    :param image_id: Filename or URL referencing a previously generated image.
    :raises ValueError: If ``image_id`` is not a bare ``*.png`` filename
        (rejects path separators/traversal such as ``"../secret.png"``).
    :raises FileNotFoundError: If no such file exists in ``IMAGES_DIR``.
    :returns: Raw PNG bytes read from disk.
    """
    fname = image_id.rsplit("/", 1)[-1].split("?", 1)[0]
    if not fname or fname != pathlib.Path(fname).name or not fname.lower().endswith(".png"):
        raise ValueError(f"Invalid image_id {image_id!r}")
    path = IMAGES_DIR / fname
    if not path.is_file():
        raise FileNotFoundError(fname)
    return path.read_bytes()


@lru_cache(maxsize=1)
def get_pipeline() -> FluxPipeline:
    """Load and cache the local diffusion pipeline.

    The model is taken from the ``LOCAL_MODEL`` environment variable
    (default: ``black-forest-labs/FLUX.1-schnell``). The pipeline is
    loaded once and cached via ``@lru_cache``. Applies VRAM-saving
    optimizations (slicing, tiling, attention slicing).

    :returns: A configured :class:`FluxPipeline` instance.
    """
    model_id = LOCAL_MODEL_ID
    logger.info(f"Loading model '{model_id}'...")
    pipe = FluxPipeline.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        device_map="balanced",
        low_cpu_mem_usage=True,
    )
    pipe.enable_vae_slicing()
    pipe.enable_vae_tiling()
    pipe.enable_attention_slicing(1)
    logger.info("Model loaded and cached.")
    return pipe


async def run_inference(
    prompt: str,
    width: int,
    height: int,
    num_inference_steps: int,
    guidance_scale: float,
) -> tuple[Image.Image, float]:
    """Run local diffusion pipeline inference.

    Serialized via :data:`_inference_lock` to prevent concurrent CUDA
    errors. Logs elapsed time and peak VRAM usage after each run.

    :param prompt: The text prompt describing the desired image.
    :param width: The requested image width in pixels.
    :param height: The requested image height in pixels.
    :param num_inference_steps: Number of denoising steps.
    :param guidance_scale: Classifier-free guidance scale.
    :returns: A tuple of (generated PIL Image, elapsed seconds).
    """
    async with _inference_lock:
        pipe = await asyncio.to_thread(get_pipeline)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        def _sync_pipe():
            with torch.no_grad():
                return pipe(
                    prompt=prompt,
                    height=height,
                    width=width,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=guidance_scale,
                )

        output = await asyncio.to_thread(_sync_pipe)
        elapsed = time.perf_counter() - start
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        logger.info(f"Inference: {elapsed:.2f}s | Peak VRAM: {peak_gb:.2f} GB")
        return output.images[0], elapsed


async def generate_image(
    model: str,
    prompt: str,
    width: int | None = None,
    height: int | None = None,
    steps: int = None,
    guidance: float = None,
    resolution: str | None = None,
    aspect_ratio: str | None = None,
    size: str | None = None,
    **kwargs,
) -> tuple[bytes, str]:
    """Generate an image from a text prompt using the specified provider.

    Routes to a local diffusion pipeline (when ``provider is None``) or
    to a cloud provider. Returns PNG bytes and the final prompt used.

    Validation of ``size``/``resolution``/``aspect_ratio`` is centralized in
    :func:`app.sizing.resolve_and_validate_size` — this is the single source
    of truth used by every caller (OpenAI-compatible router, direct image
    endpoint, and any future entry point), instead of each caller
    re-implementing its own checks.

    For the local pipeline, dimensions are resolved in this order:
    1. Explicit ``width`` + ``height``
    2. ``size`` string (``WIDTHxHEIGHT``), parsed via ``resolve_and_validate_size``
    3. ``resolution`` tier mapped via ``_RESOLUTION_TO_PIXELS``
    4. Default 1024x1024

    For cloud providers, ``resolution``, ``aspect_ratio``, ``size``, and any
    extra ``**kwargs`` (e.g. ``quality``) are forwarded as-is.

    :param model: The model identifier to look up in the provider registry.
    :param prompt: The text prompt describing the desired image.
    :param width: Pixel width — used by local pipeline only.
    :param height: Pixel height — used by local pipeline only.
    :param steps: Inference steps (local pipeline only).
    :param guidance: Guidance scale (local pipeline only).
    :param resolution: OpenRouter resolution tier (``"512"``, ``"1K"``, ``"2K"``, ``"4K"``).
    :param aspect_ratio: OpenRouter aspect ratio string (``"1:1"``, ``"16:9"``, ...).
    :param size: Explicit ``WIDTHxHEIGHT`` string or resolution tier, validated
        against ``app.sizing.VALID_SIZES`` / ``VALID_RESOLUTIONS``.
    :returns: A tuple of (PNG image bytes, prompt used for generation).
    :raises ValueError: If ``model`` is not registered in the provider registry,
        or if ``size``/``resolution``/``aspect_ratio`` fail validation.
    """
    if model not in PROVIDERS:
        raise ValueError(f"Unknown model '{model}'")
    provider = PROVIDERS[model]

    resolution, aspect_ratio, size_width, size_height = resolve_and_validate_size(
        size=size, resolution=resolution, aspect_ratio=aspect_ratio
    )

    forwarded_size = None if resolution is not None else size

    if provider is None:
        # Resolve pixel dimensions for local pipeline
        if width is None and height is None:
            width, height = size_width, size_height
        if not (width and height) and resolution:
            if resolution not in _RESOLUTION_TO_PIXELS:
                raise ValueError(
                    f"Resolution {resolution!r} is not supported by the local pipeline. "
                    f"Use one of: {sorted(_RESOLUTION_TO_PIXELS)}"
                )
            width, height = _RESOLUTION_TO_PIXELS[resolution]
        width = width or 1024
        height = height or 1024

        image, _ = await run_inference(
            prompt=prompt,
            width=width,
            height=height,
            num_inference_steps=steps or _LOCAL_DEFAULT_STEPS,
            # 0.0 is a valid guidance scale, so test for None, not truthiness.
            guidance_scale=_LOCAL_DEFAULT_GUIDANCE if guidance is None else guidance,
        )
        buf = BytesIO()
        image.save(buf, format="PNG")
        return buf.getvalue(), prompt
    else:
        return await provider.generate(
            model=model,
            prompt=prompt,
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            resolution=resolution,
            aspect_ratio=aspect_ratio,
            size=forwarded_size,
            **kwargs,
        )


async def edit_image(
    model: str,
    prompt: str,
    images: list[str] | None = None,
    size: Optional[str] = None,
    resolution: str | None = None,
    aspect_ratio: str | None = None,
    **kwargs,
) -> tuple[bytes, str]:
    """Edit an existing image using the specified provider.

    Only cloud providers support image editing; the local pipeline
    will raise ``ValueError``.

    Validation of ``size``/``resolution``/``aspect_ratio`` is centralized in
    :func:`app.sizing.resolve_and_validate_size`.

    :param model: The model identifier to look up in the provider registry.
    :param prompt: The text prompt describing the desired edit.
    :param images: Base64-encoded input images.
    :param size: Optional size string (e.g. ``"1024x1024"`` or resolution tier).
    :param resolution: OpenRouter resolution tier.
    :param aspect_ratio: OpenRouter aspect ratio string.
    :returns: A tuple of (edited PNG image bytes, revised prompt).
    :raises ValueError: If ``model`` is unknown, does not support editing,
        or if ``size``/``resolution``/``aspect_ratio`` fail validation.
    """
    # Keep compatibility with callers using the former scalar keyword.
    if images is None and "image_b64" in kwargs:
        images = [kwargs.pop("image_b64")]
    if model not in PROVIDERS:
        raise ValueError(f"Unknown model '{model}'")
    provider = PROVIDERS[model]
    if provider is None:
        raise ValueError(f"Model '{model}' does not support image editing")
    if not images:
        raise ValueError("At least one image is required for editing")

    resolution, aspect_ratio, _, _ = resolve_and_validate_size(
        size=size, resolution=resolution, aspect_ratio=aspect_ratio
    )
    forwarded_size = None if resolution is not None else size

    return await provider.edit(
        model=model,
        prompt=prompt,
        images=images,
        size=forwarded_size,
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        **kwargs,
    )
