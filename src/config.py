import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
DISCORD_GUILD_ID = int(os.environ["DISCORD_GUILD_ID"]) if os.getenv("DISCORD_GUILD_ID") else None

# Hardcoded sole authorized user for admin commands (scrape, stop, status).
# Bot DMs this user with all status output; everyone else's commands are silently ignored.
OWNER_USER_ID = 907537853737750548

TAGGER_MODEL = os.getenv("TAGGER_MODEL", "hosted_vllm/Qwen/Qwen2.5-VL-7B-Instruct-AWQ")
TAGGER_API_BASE = os.getenv("TAGGER_API_BASE", "http://localhost:8000/v1")
TAGGER_API_KEY = os.getenv("TAGGER_API_KEY", "EMPTY")

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None

SQLITE_PATH = Path(os.getenv("SQLITE_PATH", "./data/yuki.db"))
IMAGE_CACHE_DIR = Path(os.getenv("IMAGE_CACHE_DIR", "./data/images"))

TEXT_EMBED_MODEL = os.getenv("TEXT_EMBED_MODEL", "BAAI/bge-m3")
CLIP_MODEL = os.getenv("CLIP_MODEL", "ViT-B-32")
CLIP_PRETRAINED = os.getenv("CLIP_PRETRAINED", "laion2b_s34b_b79k")

SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
IMAGE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
