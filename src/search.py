"""Hybrid search: fuzzy tag match + bge-m3 semantic + CLIP cross-modal, fused via RRF."""
from dataclasses import dataclass

from rapidfuzz import fuzz, process

from . import embedder, store

RRF_K = 60  # Reciprocal Rank Fusion constant — standard value


@dataclass
class SearchHit:
    image: store.ImageRow
    score: float
    sources: dict[str, float]  # per-channel contribution, for debugging


def fuzzy_search(query: str, limit: int = 20) -> list[tuple[str, float]]:
    """rapidfuzz over caption + joined tags. Returns (image_id, 0..1 score)."""
    images = list(store.all_images())
    if not images:
        return []
    haystack = {img.id: img.caption + " " + " ".join(img.tags) for img in images}
    matches = process.extract(
        query, haystack, scorer=fuzz.WRatio, limit=limit
    )
    # rapidfuzz returns (match_text, score, key)
    return [(key, score / 100.0) for _, score, key in matches]


def semantic_text_search(query: str, limit: int = 20) -> list[tuple[str, float]]:
    vec = embedder.embed_text(query)
    return store.qdrant_search(store.TEXT_COLLECTION, vec, limit=limit)


def clip_text_search(query: str, limit: int = 20) -> list[tuple[str, float]]:
    vec = embedder.embed_clip_text(query)
    return store.qdrant_search(store.CLIP_COLLECTION, vec, limit=limit)


def _rrf(rankings: dict[str, list[tuple[str, float]]]) -> dict[str, dict[str, float]]:
    """Reciprocal Rank Fusion. Returns {image_id: {channel: contribution}}."""
    fused: dict[str, dict[str, float]] = {}
    for channel, ranked in rankings.items():
        for rank, (image_id, _) in enumerate(ranked):
            contribution = 1.0 / (RRF_K + rank + 1)
            fused.setdefault(image_id, {})[channel] = contribution
    return fused


def hybrid_search(query: str, limit: int = 5) -> list[SearchHit]:
    rankings = {
        "fuzzy": fuzzy_search(query, limit=30),
        "text": semantic_text_search(query, limit=30),
        "clip": clip_text_search(query, limit=30),
    }
    fused = _rrf(rankings)
    sorted_ids = sorted(fused.items(), key=lambda kv: sum(kv[1].values()), reverse=True)
    hits: list[SearchHit] = []
    for image_id, sources in sorted_ids[:limit]:
        img = store.get_image(image_id)
        if img is None:
            continue
        hits.append(SearchHit(image=img, score=sum(sources.values()), sources=sources))
    return hits
