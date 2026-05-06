from functools import lru_cache
from io import BytesIO

import numpy as np
import open_clip
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

from . import config


@lru_cache(maxsize=1)
def _text_model() -> SentenceTransformer:
    return SentenceTransformer(config.TEXT_EMBED_MODEL)


@lru_cache(maxsize=1)
def _clip():
    model, _, preprocess = open_clip.create_model_and_transforms(
        config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED
    )
    tokenizer = open_clip.get_tokenizer(config.CLIP_MODEL)
    model.eval()
    return model, preprocess, tokenizer


def embed_text(text: str) -> np.ndarray:
    vec = _text_model().encode(text, normalize_embeddings=True)
    return np.asarray(vec, dtype=np.float32)


def embed_image(image_bytes: bytes) -> np.ndarray:
    model, preprocess, _ = _clip()
    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    tensor = preprocess(img).unsqueeze(0)
    with torch.no_grad():
        vec = model.encode_image(tensor)
        vec = vec / vec.norm(dim=-1, keepdim=True)
    return vec.squeeze(0).cpu().numpy().astype(np.float32)


def embed_clip_text(text: str) -> np.ndarray:
    """CLIP text encoder — for cross-modal text-to-image search."""
    model, _, tokenizer = _clip()
    tokens = tokenizer([text])
    with torch.no_grad():
        vec = model.encode_text(tokens)
        vec = vec / vec.norm(dim=-1, keepdim=True)
    return vec.squeeze(0).cpu().numpy().astype(np.float32)


def text_dim() -> int:
    return _text_model().get_sentence_embedding_dimension()


def clip_dim() -> int:
    model, _, _ = _clip()
    return model.visual.output_dim
