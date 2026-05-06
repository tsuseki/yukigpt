import asyncio
import logging
from pathlib import Path

import discord
import httpx
from discord.ext import commands

from . import config, store, tagger

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("yuki")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}

intents = discord.Intents.default()
intents.message_content = True
intents.messages = True
bot = commands.Bot(command_prefix="!", intents=intents)

# Set to True to signal the running server-scrape to stop after the current channel.
_stop_requested = False


# ---------------------------------------------------------------------------
# Permissions
# ---------------------------------------------------------------------------

def _is_owner(ctx: commands.Context) -> bool:
    return ctx.author.id == config.OWNER_USER_ID


async def _dm(ctx: commands.Context, content: str) -> None:
    """Send status output to the owner's DM. Falls back to logging if DMs are closed."""
    try:
        await ctx.author.send(content)
    except discord.Forbidden:
        log.warning("cannot DM owner — DMs likely disabled. message: %s", content)


# ---------------------------------------------------------------------------
# Image ingestion helpers
# ---------------------------------------------------------------------------

def _is_image(att: discord.Attachment) -> bool:
    if att.content_type and att.content_type.startswith("image/"):
        return True
    return Path(att.filename).suffix.lower() in IMAGE_EXTS


async def _ingest_attachment(msg: discord.Message, att: discord.Attachment) -> bool:
    if store.already_indexed(msg.id, att.url):
        return False
    async with httpx.AsyncClient(timeout=30) as http:
        r = await http.get(att.url)
        r.raise_for_status()
        image_bytes = r.content

    local_path = config.IMAGE_CACHE_DIR / f"{msg.id}_{att.filename}"
    local_path.write_bytes(image_bytes)

    mime = att.content_type or "image/png"
    try:
        result = await asyncio.to_thread(tagger.tag_image, image_bytes, mime)
    except Exception:
        log.exception("tagger failed for %s", att.url)
        return False

    await asyncio.to_thread(
        store.upsert,
        discord_msg_id=msg.id,
        channel_id=msg.channel.id,
        author_id=msg.author.id,
        url=att.url,
        local_path=str(local_path),
        caption=result.caption,
        tags=result.tags,
        created_at=msg.created_at.isoformat(),
        image_bytes=image_bytes,
    )
    log.info("indexed %s — %s", att.filename, ", ".join(result.tags[:5]))
    return True


# ---------------------------------------------------------------------------
# Bot events
# ---------------------------------------------------------------------------

@bot.event
async def on_ready():
    store.init()
    log.info("logged in as %s (id=%s)", bot.user, bot.user.id)


@bot.event
async def on_message(msg: discord.Message):
    if msg.author.bot:
        return
    for att in msg.attachments:
        if _is_image(att):
            try:
                await _ingest_attachment(msg, att)
            except Exception:
                log.exception("ingest failed")
    await bot.process_commands(msg)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

@bot.command(name="scrape")
async def scrape(ctx: commands.Context, channel: discord.TextChannel | None = None, limit: int = 200):
    """!scrape [#channel] [limit] — backfill historical images from one channel."""
    if not _is_owner(ctx):
        return
    target = channel or ctx.channel
    await _dm(ctx, f"Scraping last {limit} messages of #{target.name} …")
    indexed = skipped = 0
    async for msg in target.history(limit=limit, oldest_first=False):
        for att in msg.attachments:
            if not _is_image(att):
                continue
            try:
                if await _ingest_attachment(msg, att):
                    indexed += 1
                else:
                    skipped += 1
            except Exception:
                log.exception("scrape ingest failed")
    await _dm(ctx, f"Done #{target.name}: {indexed} new, {skipped} already-indexed.")


@bot.command(name="scrape_server")
async def scrape_server(ctx: commands.Context):
    """!scrape_server — scrape every readable text channel in the server.

    Progress is saved after each channel so you can stop with !stop_scrape
    and resume later by running the command again.
    """
    if not _is_owner(ctx):
        return

    global _stop_requested
    _stop_requested = False

    guild = ctx.guild
    if guild is None:
        await _dm(ctx, "This command must be run inside a server.")
        return

    channels = [
        ch for ch in guild.text_channels
        if ch.permissions_for(guild.me).read_message_history
    ]

    total_channels = len(channels)
    await _dm(
        ctx,
        f"Starting server-wide scrape across {total_channels} channels in {guild.name}. "
        f"Use `!stop_scrape` to pause and resume later.",
    )

    grand_indexed = grand_skipped = 0

    for ch_num, channel in enumerate(channels, 1):
        if _stop_requested:
            await _dm(
                ctx,
                f"Scrape paused after {ch_num - 1}/{total_channels} channels "
                f"({grand_indexed} new, {grand_skipped} already-indexed). "
                f"Run `!scrape_server` again to resume.",
            )
            return

        oldest_msg_id, completed = store.get_scrape_progress(channel.id)
        if completed:
            log.info("channel %s already fully scraped, skipping", channel.name)
            continue

        # Resume from where we left off: fetch messages older than our checkpoint.
        before_target = discord.Object(id=oldest_msg_id) if oldest_msg_id else None
        log.info(
            "scraping %s (%d/%d), resuming from msg_id=%s",
            channel.name, ch_num, total_channels, oldest_msg_id,
        )

        ch_indexed = ch_skipped = 0
        current_oldest: int | None = oldest_msg_id

        try:
            async for msg in channel.history(limit=None, before=before_target, oldest_first=False):
                if _stop_requested:
                    break
                current_oldest = msg.id
                for att in msg.attachments:
                    if not _is_image(att):
                        continue
                    try:
                        if await _ingest_attachment(msg, att):
                            ch_indexed += 1
                        else:
                            ch_skipped += 1
                    except Exception:
                        log.exception("scrape_server ingest failed for %s in %s", att.url, channel.name)

                # Save a checkpoint every 500 messages so we don't lose much on a crash.
                if (ch_indexed + ch_skipped) % 500 == 0 and (ch_indexed + ch_skipped) > 0:
                    store.save_scrape_progress(channel.id, current_oldest, completed=False)

        except discord.Forbidden:
            log.warning("no permission to read history of #%s, skipping", channel.name)
            store.save_scrape_progress(channel.id, current_oldest, completed=True)
            continue

        channel_done = not _stop_requested
        store.save_scrape_progress(channel.id, current_oldest, completed=channel_done)

        grand_indexed += ch_indexed
        grand_skipped += ch_skipped
        log.info(
            "finished #%s: %d new, %d skipped (channel %d/%d)",
            channel.name, ch_indexed, ch_skipped, ch_num, total_channels,
        )

        if _stop_requested:
            await _dm(
                ctx,
                f"Scrape paused mid-channel #{channel.name} "
                f"({grand_indexed} new, {grand_skipped} already-indexed so far). "
                f"Run `!scrape_server` again to resume.",
            )
            return

        # Progress ping per channel so you can watch it from your DMs.
        await _dm(
            ctx,
            f"[{ch_num}/{total_channels}] #{channel.name}: "
            f"{ch_indexed} new, {ch_skipped} already-indexed.",
        )

        # Brief pause between channels to be polite to Discord's API.
        await asyncio.sleep(1)

    await _dm(
        ctx,
        f"Server-wide scrape complete! {grand_indexed} new images indexed, "
        f"{grand_skipped} already present.",
    )


@bot.command(name="stop_scrape")
async def stop_scrape(ctx: commands.Context):
    """!stop_scrape — signal the running server scrape to stop after the current channel."""
    if not _is_owner(ctx):
        return
    global _stop_requested
    _stop_requested = True
    await _dm(ctx, "Stop requested — scrape will pause after the current channel finishes.")


@bot.command(name="scrape_status")
async def scrape_status(ctx: commands.Context):
    """!scrape_status — show which channels have been fully scraped."""
    if not _is_owner(ctx):
        return
    guild = ctx.guild
    if guild is None:
        await _dm(ctx, "Must be run inside a server.")
        return

    channels = [
        ch for ch in guild.text_channels
        if ch.permissions_for(guild.me).read_message_history
    ]

    lines = []
    for ch in channels:
        _, completed = store.get_scrape_progress(ch.id)
        status = "done" if completed else "pending/in-progress"
        lines.append(f"#{ch.name}: {status}")

    if not lines:
        await _dm(ctx, "No readable channels found.")
        return

    # Discord message limit is 2000 chars; chunk if needed.
    chunk = ""
    for line in lines:
        if len(chunk) + len(line) + 1 > 1900:
            await _dm(ctx, f"```\n{chunk}```")
            chunk = ""
        chunk += line + "\n"
    if chunk:
        await _dm(ctx, f"```\n{chunk}```")


def main():
    bot.run(config.DISCORD_TOKEN)


if __name__ == "__main__":
    main()
