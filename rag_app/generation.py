from dataclasses import dataclass

from openai import OpenAI


DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"


@dataclass(frozen=True)
class DeepSeekConfig:
    api_key: str
    base_url: str
    model: str


def deepseek_config(environ: dict[str, str]) -> DeepSeekConfig:
    api_key = environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise ValueError("Missing DEEPSEEK_API_KEY. Add it to .env and try again.")
    return DeepSeekConfig(
        api_key=api_key,
        base_url=environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL),
        model=environ.get("DEEPSEEK_MODEL", DEFAULT_DEEPSEEK_MODEL),
    )


def generate_answer(prompt: str, config: DeepSeekConfig) -> str:
    client = OpenAI(api_key=config.api_key, base_url=config.base_url)
    response = client.chat.completions.create(
        model=config.model,
        messages=[
            {"role": "system", "content": "You are a careful RAG assistant."},
            {"role": "user", "content": prompt},
        ],
    )
    return response.choices[0].message.content or ""


def generate_answer_stream(prompt: str, config: DeepSeekConfig):
    client = OpenAI(api_key=config.api_key, base_url=config.base_url)
    stream = client.chat.completions.create(
        model=config.model,
        messages=[
            {"role": "system", "content": "You are a careful RAG assistant."},
            {"role": "user", "content": prompt},
        ],
        stream=True,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        content = chunk.choices[0].delta.content
        if content:
            yield content
