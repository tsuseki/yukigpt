# YukiGPT Image Tagger — Plan & Setup

Personal Discord image scraper + tagger + fuzzy/semantic search sandbox.
Scoped as a learning vehicle that rhymes with the AI-sistant pilot stack
(vLLM + Qdrant + bge-m3) — same components, throwaway domain.

---

## 1. Architecture

```
Discord ──► bot.py (discord.py)
              │
              ├── tagger.py ──► LiteLLM ──► vLLM (WSL2) ──► Qwen2.5-VL-7B-Instruct-AWQ on 3090
              │                                              {caption, [tags]}
              │
              ├── embedder.py
              │      ├── bge-m3 (text)            ──► 1024-dim
              │      └── open_clip ViT-B-32 (img) ──► 512-dim
              │
              └── store.py
                     ├── SQLite (./data/yuki.db)        — metadata + scrape checkpoints
                     └── Qdrant (Docker, :6333)         — yuki_text + yuki_clip collections

Search (search.py) — Reciprocal Rank Fusion over three rankings:
  • fuzzy        — rapidfuzz WRatio over caption + tag string
  • text-semantic — bge-m3(query) → yuki_text
  • clip-cross    — CLIP-text(query) → yuki_clip
```

Why this shape: every piece (vLLM, Qdrant, bge-m3, LiteLLM, RRF hybrid)
is a building block we'll reuse in the AI-sistant pilot. Discord is the
throwaway ingest layer.

---

## 2. Layout

```
yukigpt/
├── docker-compose.yml          # Qdrant on :6333
├── pyproject.toml              # py>=3.10, deps: discord.py, qdrant, sentence-transformers, open-clip, litellm, rapidfuzz
├── .env.example                # DISCORD_TOKEN, TAGGER_MODEL, TAGGER_API_BASE, ...
├── PLAN.md                     # this file
└── src/
    ├── config.py               # env loader
    ├── tagger.py               # LiteLLM call to vLLM-served Qwen2.5-VL
    ├── embedder.py             # bge-m3 + open_clip wrappers
    ├── store.py                # SQLite + Qdrant
    ├── search.py               # fuzzy + semantic + CLIP, RRF fusion
    └── bot.py                  # Discord bot — events + commands
```

---

## 3. Setup checklist

### Done (autonomous prep)
- [x] WSL2 kernel updated
- [x] "Virtual Machine Platform" Windows feature enabled
- [x] Qdrant Docker image pulled (`qdrant/qdrant:v1.12.4`)
- [x] Python 3.10 venv at `.venv/`
- [x] All Python deps installed
- [x] Torch reinstalled with CUDA 12.4 (3090 verified via `torch.cuda.is_available()`)
- [x] Module imports smoke-tested

### Blocked on user

#### Step A — BIOS virtualization (one-time)
- Reboot, enter BIOS (usually `Del` / `F2` / `F10` at boot)
- Enable **Intel VT-x** (Intel) or **SVM Mode** (AMD), under
  *Advanced → CPU Configuration*
- Save & exit. Confirm with:
  ```powershell
  systeminfo | findstr "Virtualization"
  ```
  Should now read `Yes`.

#### Step B — Install Ubuntu in WSL2
After BIOS reboot:
```powershell
wsl --install -d Ubuntu-22.04
```
On first launch, set a Linux username + password. (Used for `sudo`,
nothing else — pick something easy.)

#### Step C — Install vLLM + serve Qwen
Inside WSL Ubuntu:
```bash
sudo apt update && sudo apt install -y python3.10-venv
python3 -m venv ~/vllm-venv
source ~/vllm-venv/bin/activate
pip install vllm

# First run downloads ~6 GB to ~/.cache/huggingface
vllm serve Qwen/Qwen2.5-VL-7B-Instruct-AWQ \
  --quantization awq \
  --max-model-len 8192 \
  --port 8000
```
Leave the terminal running. Verify from Windows PowerShell:
```powershell
curl http://localhost:8000/v1/models
```

#### Step D — Discord bot registration
1. https://discord.com/developers/applications → **New Application**
2. **Bot** tab → enable **Message Content Intent** (off by default)
3. Copy the bot token
4. **OAuth2 → URL Generator** → scopes `bot` →
   permissions: `View Channels`, `Read Message History`,
   `Send Messages`, `Attach Files`
5. Open the generated URL → invite bot to your personal server

#### Step E — Configure & launch
```powershell
cd F:\vibecoding\yukigpt
copy .env.example .env
notepad .env                       # paste DISCORD_TOKEN
docker compose up -d               # Qdrant
.\.venv\Scripts\Activate.ps1
python -m src.bot
```

First bot start triggers a one-time download of bge-m3 (~2 GB) and
CLIP weights (~600 MB) to your HuggingFace cache.

---

## 4. Usage

All commands are locked to a single hardcoded Discord user ID
(`OWNER_USER_ID` in `config.py`). Anyone else's commands are silently
ignored. All bot output goes to the owner's DMs, so the bot needs no
Send Messages permission anywhere — fits the read-only invite. When
the Qwen-LoRA reply persona lands later, this gates open up to a
slash-command + ephemeral model.

Bot is **scrape-only** for now. Search/analysis happens offline against
the SQLite + Qdrant stores using `search.py` directly (notebook or
script). User-facing search commands will land later alongside the
Qwen-LoRA reply persona.

| Command | What it does |
|---|---|
| (auto) | Any image posted in a channel the bot can see is tagged + indexed |
| `!scrape [#channel] [limit]` | Backfill last N messages from one channel (default 200, current channel) |
| `!scrape_server` | Scrape every readable text channel server-wide. Resumable. |
| `!stop_scrape` | Pause the current `!scrape_server` after the active channel |
| `!scrape_status` | DM a per-channel done/pending list |

Server-wide scrape state lives in the SQLite `scrape_progress` table:
oldest message ID per channel, plus a `completed` flag. Re-running
`!scrape_server` resumes from the saved checkpoint per channel and
skips channels already marked complete.

---

## 5. What's deliberately not built (yet)

- **Slash commands.** Only prefix commands. App-command setup adds
  guild-sync ceremony with no functional gain for a personal bot.
- **Provider switching.** Hardcoded to local vLLM via LiteLLM's
  `hosted_vllm/` provider. No Ollama/cloud fallback.
- **Multi-image messages in search results.** Bot replies with text +
  URLs, not embedded thumbnails — Discord renders the URL preview
  anyway.
- **Booru-style fine tagging (WD-Tagger).** Easy bolt-on later if
  the corpus is anime-heavy and Qwen's general tags feel coarse.
- **Tag normalization / synonym collapse.** Live with raw VLM output
  for now; add a stoplist or alias map only if search quality demands.

---

## 6. Known sharp edges

- **CUDA torch on Windows.** Confirmed working with `torch 2.6.0+cu124`.
  If a future `pip install` reinstalls plain `torch` from PyPI you'll
  silently lose CUDA. Fix:
  `pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu124`
- **VRAM budget on 3090.** Qwen2.5-VL-7B-AWQ ≈ 6 GB. bge-m3 ≈ 2 GB on
  GPU. CLIP ≈ 1 GB. Comfortable headroom; tight only if you also run
  a game.
- **Docker Desktop ↔ WSL2.** Docker's Linux engine uses WSL2 as the
  backend — both unblock together once BIOS virt is on.
- **Discord rate limits.** `target.history()` paginates server-side;
  the 500-message checkpoint cadence in `store.save_scrape_progress`
  is a crash-safety net, not a rate-limit safeguard. Discord's own
  rate-limiter throttles transparently.
- **Message Content Intent.** Without enabling it in the developer
  portal, the bot sees no message bodies and `!commands` won't fire.

---

## 7. Bridge to the pilot

When this works, the transferable pieces:

| YukiGPT | AI-sistant pilot |
|---|---|
| vLLM + Qwen2.5-VL-7B-AWQ | Same runtime; swap to text-only Qwen or GaMS-27B for SI |
| bge-m3 embeddings | Identical — already the recommended embedder in [research/02](../AI-sistant/research/02_local_models_stack.md) |
| Qdrant + RRF hybrid | Same retrieval pattern over customer documents |
| LiteLLM as model facade | Same — repointed at Bedrock for cloud-first v1 |
| SQLite + Qdrant dual store | Postgres + Qdrant in the pilot, same shape |

Discord ingest, image-specific tagging, and the bot itself do not
transfer — they're sandbox-only.
