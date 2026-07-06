import base64
from dataclasses import dataclass
from pathlib import Path

from openai import OpenAI


DEFAULT_VISION_MODEL = "deepseek-vl2"
DEFAULT_VISION_PROMPT = "请用中文描述这张图片中对知识库问答有帮助的信息。不要编造看不见的细节。"


@dataclass(frozen=True)
class VisionConfig:
    enabled: bool
    api_key: str
    base_url: str
    model: str
    prompt: str


def _is_true(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "y", "on"}


def vision_config(environ: dict[str, str]) -> VisionConfig:
    api_key = environ.get("DEEPSEEK_VISION_API_KEY") or environ.get("DEEPSEEK_API_KEY") or ""
    base_url = environ.get("DEEPSEEK_VISION_BASE_URL", "")
    enabled = _is_true(environ.get("RAG_ENABLE_IMAGE_DESCRIPTION")) and bool(api_key) and bool(base_url)
    return VisionConfig(
        enabled=enabled,
        api_key=api_key,
        base_url=base_url,
        model=environ.get("DEEPSEEK_VISION_MODEL", DEFAULT_VISION_MODEL),
        prompt=environ.get("DEEPSEEK_VISION_PROMPT", DEFAULT_VISION_PROMPT),
    )


def image_data_url(path: Path) -> str:
    mime_type = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(path.suffix.lower(), "application/octet-stream")
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{payload}"


def describe_image_with_deepseek(path: Path, config: VisionConfig) -> str:
    if not config.enabled:
        return ""

    client = OpenAI(api_key=config.api_key, base_url=config.base_url)
    response = client.chat.completions.create(
        model=config.model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": config.prompt},
                    {"type": "image_url", "image_url": {"url": image_data_url(path)}},
                ],
            }
        ],
    )
    return response.choices[0].message.content or ""


def describe_image_from_env(path: Path, environ: dict[str, str]) -> str:
    config = vision_config(environ)
    return describe_image_with_deepseek(path, config)
