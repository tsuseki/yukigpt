import base64
import json
import re
from dataclasses import dataclass

import litellm

from . import config

PROMPT = """You are tagging an image for a personal search index.

Return strict JSON, no prose, with this shape:
{
  "caption": "<one-sentence factual description, <=160 chars>",
  "tags": ["<short tag>", ...]
}

Rules:
- 8 to 15 tags. Lowercase. Single words or short phrases (max 3 words).
- Mix concrete (objects, people-count, setting, colors) and abstract (mood, style, genre).
- No hashtags, no punctuation in tags.
- If text is visible in the image, include the most salient phrase as one tag, prefixed `text:`.
"""


@dataclass
class TagResult:
    caption: str
    tags: list[str]


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
    return json.loads(text)


def tag_image(image_bytes: bytes, mime: str = "image/png") -> TagResult:
    b64 = base64.standard_b64encode(image_bytes).decode("ascii")
    resp = litellm.completion(
        model=config.TAGGER_MODEL,
        api_base=config.TAGGER_API_BASE,
        api_key=config.TAGGER_API_KEY,
        max_tokens=600,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ],
    )
    raw = resp.choices[0].message.content
    data = _extract_json(raw)
    tags = [t.strip().lower() for t in data.get("tags", []) if t and t.strip()]
    return TagResult(caption=data.get("caption", "").strip(), tags=tags)
