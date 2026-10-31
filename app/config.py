import os
from typing import Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load .env before any os.getenv() below. This module is imported first
# (via app.routers.direct_image), so the load must happen here.
load_dotenv()


# ── Application-wide constants (single source of truth) ───────────────

DEFAULT_STEPS: int = int(os.getenv("FLUX_DEFAULT_STEPS") or "4")
DEFAULT_GUIDANCE: float = float(os.getenv("FLUX_DEFAULT_GUIDANCE") or "1.0")
LOCAL_MODEL_ID: str = os.getenv("LOCAL_MODEL", "black-forest-labs/FLUX.1-schnell")

IMAGES_DIR_STR: str = "/app/static/images"

MAX_UPLOAD_BYTES: int = int(os.getenv("MAX_UPLOAD_BYTES") or str(50 * 1024 * 1024))
MAX_IMAGE_PIXELS: int = int(os.getenv("MAX_IMAGE_PIXELS") or "25_000_000")

DEFAULT_MAX_STORED_IMAGES: int = int(os.getenv("MAX_STORED_IMAGES") or "500")
MAX_EDIT_IMAGES: int = int(os.getenv("MAX_EDIT_IMAGES") or "10")

OPENROUTER_MODEL_SIZES: dict[str, list[str]] = {
    "openai/gpt-image-1": ["1536x1024", "1024x1536", "1024x1024"],
    "openai/gpt-5-image": ["1792x1024", "1024x1792", "1024x1024"],
    "openai/gpt-5-image-mini": ["1792x1024", "1024x1792", "1024x1024"],
    "openai/gpt-5.4-image-2": ["1792x1024", "1024x1792", "1024x1024"],
    "google/gemini-3.1-flash-image-preview": ["1024x1024"],
    "google/gemini-3-pro-image-preview": ["1024x1024"],
    "google/gemini-2.5-flash-image": ["1024x1024"],
}


class TextToImageRequest(BaseModel):
    """Request model for the legacy POST /generate endpoint."""
    model: str = Field(
        default_factory=lambda: os.getenv("LOCAL_MODEL", "black-forest-labs/FLUX.1-schnell")
    )
    prompt: str
    width: int = 1024
    height: int = 1024
    num_inference_steps: int = Field(
        default_factory=lambda: int(os.getenv("FLUX_DEFAULT_STEPS") or "4")
    )
    guidance_scale: float = Field(
        default_factory=lambda: float(os.getenv("FLUX_DEFAULT_GUIDANCE") or "1.0")
    )


class ImageGenerationRequest(BaseModel):
    model: str = Field(
        default_factory=lambda: os.getenv("LOCAL_MODEL", "black-forest-labs/FLUX.1-schnell")
    )
    prompt: str
    n: int = 1
    size: Optional[str] = None
    resolution: Optional[str] = None
    aspect_ratio: Optional[str] = None
    quality: Optional[str] = None
    response_format: str = "b64_json"


class ImageEditRequest(BaseModel):
    model: str = Field(
        default_factory=lambda: os.getenv("LOCAL_MODEL", "black-forest-labs/FLUX.1-schnell")
    )
    prompt: str
    image: Optional[str] = None        # base64-encoded input image (standard OpenAI format)
    image_urls: Optional[list[str]] = None  # OpenWebUI format: internal file paths or URLs
    n: int = 1
    size: Optional[str] = None
    resolution: Optional[str] = None
    aspect_ratio: Optional[str] = None
    response_format: str = "b64_json"


class ImageObject(BaseModel):
    b64_json: Optional[str] = None
    url: Optional[str] = None
    revised_prompt: Optional[str] = None


class ImageGenerationResponse(BaseModel):
    created: int
    data: list[ImageObject]
