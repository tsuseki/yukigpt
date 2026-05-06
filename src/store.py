import json
import sqlite3
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from . import config, embedder

TEXT_COLLECTION = "yuki_text"
CLIP_COLLECTION = "yuki_clip"


@dataclass
class ImageRow:
    id: str
    discord_msg_id: int
    channel_id: int
    author_id: int
    url: str
    local_path: str
    caption: str
    tags: list[str]
    created_at: str


def _qdrant() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL, api_key=config.QDRANT_API_KEY)


def init() -> None:
    Path(config.SQLITE_PATH).parent.mkdir(parents=True, exist_ok=True)
    with _sqlite() as db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS images (
                id TEXT PRIMARY KEY,
                discord_msg_id INTEGER NOT NULL,
                channel_id INTEGER NOT NULL,
                author_id INTEGER NOT NULL,
                url TEXT NOT NULL,
                local_path TEXT NOT NULL,
                caption TEXT NOT NULL,
                tags TEXT NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE(discord_msg_id, url)
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS ix_images_channel ON images(channel_id)")
        # Tracks per-channel scrape progress so a server-wide scrape can be stopped and resumed.
        # oldest_msg_id: the Discord message ID we last processed (oldest seen so far).
        # completed: 1 when we've reached the beginning of the channel's history.
        db.execute("""
            CREATE TABLE IF NOT EXISTS scrape_progress (
                channel_id INTEGER PRIMARY KEY,
                oldest_msg_id INTEGER,
                completed INTEGER NOT NULL DEFAULT 0
            )
        """)

    client = _qdrant()
    existing = {c.name for c in client.get_collections().collections}
    if TEXT_COLLECTION not in existing:
        client.create_collection(
            TEXT_COLLECTION,
            vectors_config=qm.VectorParams(size=embedder.text_dim(), distance=qm.Distance.COSINE),
        )
    if CLIP_COLLECTION not in existing:
        client.create_collection(
            CLIP_COLLECTION,
            vectors_config=qm.VectorParams(size=embedder.clip_dim(), distance=qm.Distance.COSINE),
        )


@contextmanager
def _sqlite():
    conn = sqlite3.connect(config.SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def already_indexed(discord_msg_id: int, url: str) -> bool:
    with _sqlite() as db:
        cur = db.execute(
            "SELECT 1 FROM images WHERE discord_msg_id = ? AND url = ?",
            (discord_msg_id, url),
        )
        return cur.fetchone() is not None


def upsert(
    *,
    discord_msg_id: int,
    channel_id: int,
    author_id: int,
    url: str,
    local_path: str,
    caption: str,
    tags: list[str],
    created_at: str,
    image_bytes: bytes,
) -> str:
    image_id = str(uuid.uuid4())
    text_blob = caption + " " + " ".join(tags)
    text_vec = embedder.embed_text(text_blob)
    clip_vec = embedder.embed_image(image_bytes)

    with _sqlite() as db:
        db.execute(
            """INSERT OR IGNORE INTO images
               (id, discord_msg_id, channel_id, author_id, url, local_path,
                caption, tags, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                image_id, discord_msg_id, channel_id, author_id, url, local_path,
                caption, json.dumps(tags), created_at,
            ),
        )

    payload = {
        "image_id": image_id,
        "caption": caption,
        "tags": tags,
        "url": url,
        "channel_id": channel_id,
    }
    client = _qdrant()
    client.upsert(
        TEXT_COLLECTION,
        points=[qm.PointStruct(id=image_id, vector=text_vec.tolist(), payload=payload)],
    )
    client.upsert(
        CLIP_COLLECTION,
        points=[qm.PointStruct(id=image_id, vector=clip_vec.tolist(), payload=payload)],
    )
    return image_id


def get_image(image_id: str) -> ImageRow | None:
    with _sqlite() as db:
        row = db.execute("SELECT * FROM images WHERE id = ?", (image_id,)).fetchone()
    if not row:
        return None
    return ImageRow(
        id=row["id"],
        discord_msg_id=row["discord_msg_id"],
        channel_id=row["channel_id"],
        author_id=row["author_id"],
        url=row["url"],
        local_path=row["local_path"],
        caption=row["caption"],
        tags=json.loads(row["tags"]),
        created_at=row["created_at"],
    )


def all_images() -> Iterable[ImageRow]:
    with _sqlite() as db:
        rows = db.execute("SELECT * FROM images").fetchall()
    for row in rows:
        yield ImageRow(
            id=row["id"],
            discord_msg_id=row["discord_msg_id"],
            channel_id=row["channel_id"],
            author_id=row["author_id"],
            url=row["url"],
            local_path=row["local_path"],
            caption=row["caption"],
            tags=json.loads(row["tags"]),
            created_at=row["created_at"],
        )


def get_scrape_progress(channel_id: int) -> tuple[int | None, bool]:
    """Return (oldest_msg_id, completed) for a channel. oldest_msg_id is None if never started."""
    with _sqlite() as db:
        row = db.execute(
            "SELECT oldest_msg_id, completed FROM scrape_progress WHERE channel_id = ?",
            (channel_id,),
        ).fetchone()
    if row is None:
        return None, False
    return row["oldest_msg_id"], bool(row["completed"])


def save_scrape_progress(channel_id: int, oldest_msg_id: int | None, completed: bool) -> None:
    with _sqlite() as db:
        db.execute(
            """INSERT INTO scrape_progress (channel_id, oldest_msg_id, completed)
               VALUES (?, ?, ?)
               ON CONFLICT(channel_id) DO UPDATE SET
                   oldest_msg_id = excluded.oldest_msg_id,
                   completed = excluded.completed""",
            (channel_id, oldest_msg_id, int(completed)),
        )


def reset_scrape_progress(channel_id: int | None = None) -> None:
    """Clear progress for one channel or all channels (channel_id=None)."""
    with _sqlite() as db:
        if channel_id is None:
            db.execute("DELETE FROM scrape_progress")
        else:
            db.execute("DELETE FROM scrape_progress WHERE channel_id = ?", (channel_id,))


def qdrant_search(collection: str, vec: np.ndarray, limit: int = 20) -> list[tuple[str, float]]:
    client = _qdrant()
    hits = client.search(collection, query_vector=vec.tolist(), limit=limit)
    return [(h.payload["image_id"], float(h.score)) for h in hits]
