import asyncio
import base64
import html
import io
import json
import os
import random
import re
import secrets
import shutil
import sqlite3
import subprocess
import tempfile
import time
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

import httpx
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

# --- Настройки из переменных окружения (Railway / локально) ---
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
TMDB_LANG = os.getenv("TMDB_LANG", "ru-RU").strip()
TMDB_REGION = os.getenv("TMDB_REGION", "UA").strip().upper()
SERPAPI_API_KEY = os.getenv("SERPAPI_API_KEY", "").strip()  # Google Lens обратный поиск
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()  # Whisper расшифровка речи
GROQ_WHISPER_MODEL = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo").strip()
YTDLP_COOKIES_B64 = os.getenv("YTDLP_COOKIES_B64", "").strip()
YTDLP_COOKIES_TXT = os.getenv("YTDLP_COOKIES_TXT", "").strip()

_railway_domain = os.getenv("RAILWAY_PUBLIC_DOMAIN", "").strip()
PUBLIC_BASE_URL = (
    os.getenv("PUBLIC_BASE_URL", "").strip().rstrip("/")
    or (f"https://{_railway_domain}" if _railway_domain else "")
)

DB_PATH = os.getenv("DB_PATH", "kinohub.db")
PAIR_TTL_SECONDS = 600  # 10 минут на сканирование QR-кода
TMP_IMG_TTL_SECONDS = 300  # 5 минут жизни временного кадра для Google Lens

APP_BRAND = "КіноБатя"
VIDEO_URL_RE = re.compile(
    r"(https?://(?:www\.|m\.|vm\.|vt\.)?(?:tiktok\.com|instagram\.com|youtube\.com|youtu\.be)/[^\s]+)",
    re.IGNORECASE,
)
IG_CODE_RE = re.compile(r"instagram\.com/(?:reel|reels|p)/([A-Za-z0-9_-]+)", re.IGNORECASE)
BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,uk;q=0.8,ru;q=0.7",
}

# Временное хранилище обрезанных кадров в памяти для Google Lens (без сторонних хостингов)
TEMP_IMAGES: Dict[str, Tuple[bytes, str, float]] = {}


def _cleanup_temp_images() -> None:
    now = time.time()
    expired = [k for k, (_, _, exp) in TEMP_IMAGES.items() if exp < now]
    for k in expired:
        TEMP_IMAGES.pop(k, None)


def _store_temp_image(img_bytes: bytes, mime_type: str = "image/jpeg") -> Optional[str]:
    if not PUBLIC_BASE_URL:
        return None
    _cleanup_temp_images()
    token = secrets.token_urlsafe(16)
    TEMP_IMAGES[token] = (img_bytes, mime_type, time.time() + TMP_IMG_TTL_SECONDS)
    return f"{PUBLIC_BASE_URL}/api/tmp/{token}.jpg"


# --- Сжатие и умная обрезка скриншотов (Pillow) ---
def _compress_image(img_bytes: bytes, max_side: int = 1024, quality: int = 82) -> Tuple[bytes, str]:
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(img_bytes)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=quality, optimize=True)
            return buf.getvalue(), "image/jpeg"
    except Exception:
        return img_bytes, "image/jpeg"


def _crop_center_for_lens(img_bytes: bytes) -> Tuple[bytes, str]:
    """Если это вертикальный скриншот TikTok/Reels, вырезаем центральную область без чёрных полей и кнопок."""
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(img_bytes)) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode != "RGB":
                im = im.convert("RGB")
            w, h = im.size
            # Вертикальный телефонный скриншот (например 9:16 / 9:20)
            if h / max(w, 1) >= 1.65:
                # Убираем верхние/нижние поля и правую полоску иконок лайков
                top = int(h * 0.22)
                bottom = int(h * 0.72)
                left = 0
                right = int(w * 0.88)
                im = im.crop((left, top, right, bottom))

            # Дополнительно подрезаем почти чисто-чёрные горизонтальные полосы сверху/снизу
            gray = im.convert("L")
            gw, gh = gray.size
            pixels = gray.load()
            y_start = 0
            for y in range(gh):
                avg = sum(pixels[x, y] for x in range(0, gw, max(1, gw // 20))) / max(1, len(range(0, gw, max(1, gw // 20))))
                if avg > 14:
                    y_start = y
                    break
            y_end = gh
            for y in range(gh - 1, -1, -1):
                avg = sum(pixels[x, y] for x in range(0, gw, max(1, gw // 20))) / max(1, len(range(0, gw, max(1, gw // 20))))
                if avg > 14:
                    y_end = y + 1
                    break
            if y_end - y_start > int(gh * 0.35):
                im = im.crop((0, y_start, gw, y_end))

            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=86, optimize=True)
            return buf.getvalue(), "image/jpeg"
    except Exception:
        return _compress_image(img_bytes, max_side=1024, quality=85)


# --- База данных SQLite ---
def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_db() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                telegram_id INTEGER PRIMARY KEY,
                username TEXT,
                first_name TEXT,
                token TEXT UNIQUE NOT NULL,
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pair_codes (
                code TEXT PRIMARY KEY,
                telegram_id INTEGER,
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS watchlist (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                telegram_id INTEGER NOT NULL,
                title TEXT NOT NULL,
                media_type TEXT DEFAULT 'movie',
                tmdb_id TEXT DEFAULT '',
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_saves (
                save_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                media_type TEXT DEFAULT 'movie',
                tmdb_id TEXT DEFAULT '',
                created_at INTEGER NOT NULL
            )
            """
        )
        try:
            conn.execute("ALTER TABLE watchlist ADD COLUMN watched INTEGER DEFAULT 0")
        except sqlite3.OperationalError:
            pass
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pending_urls (
                url_id TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.commit()


def upsert_user(telegram_id: int, username: str, first_name: str) -> str:
    with get_db() as conn:
        row = conn.execute(
            "SELECT token FROM users WHERE telegram_id = ?", (telegram_id,)
        ).fetchone()
        if row:
            conn.execute(
                "UPDATE users SET username = ?, first_name = ? WHERE telegram_id = ?",
                (username, first_name, telegram_id),
            )
            conn.commit()
            return row["token"]

        token = secrets.token_urlsafe(32)
        conn.execute(
            "INSERT INTO users (telegram_id, username, first_name, token, created_at) VALUES (?, ?, ?, ?, ?)",
            (telegram_id, username, first_name, token, int(time.time())),
        )
        conn.commit()
        return token


def get_user_by_token(token: str) -> Optional[sqlite3.Row]:
    if not token:
        return None
    with get_db() as conn:
        return conn.execute("SELECT * FROM users WHERE token = ?", (token,)).fetchone()


def save_pending_item(title: str, media_type: str = "movie", tmdb_id: str = "") -> str:
    now = int(time.time())
    save_id = secrets.token_hex(6)
    with get_db() as conn:
        conn.execute("DELETE FROM pending_saves WHERE created_at < ?", (now - 172800,))
        conn.execute(
            "INSERT INTO pending_saves (save_id, title, media_type, tmdb_id, created_at) VALUES (?, ?, ?, ?, ?)",
            (save_id, title[:200], media_type, str(tmdb_id), now),
        )
        conn.commit()
    return save_id


def add_watchlist_item(
    telegram_id: int, title: str, media_type: str = "movie", tmdb_id: str = ""
) -> bool:
    clean_title = title.strip()
    if not clean_title:
        return False
    with get_db() as conn:
        existing = conn.execute(
            """
            SELECT id FROM watchlist
            WHERE telegram_id = ? AND (
                (? != '' AND tmdb_id = ?) OR lower(title) = lower(?)
            )
            LIMIT 1
            """,
            (telegram_id, str(tmdb_id), str(tmdb_id), clean_title),
        ).fetchone()
        if existing:
            return False
        conn.execute(
            "INSERT INTO watchlist (telegram_id, title, media_type, tmdb_id, created_at) VALUES (?, ?, ?, ?, ?)",
            (telegram_id, clean_title, media_type, str(tmdb_id), int(time.time())),
        )
        conn.commit()
    return True


# --- Утилиты FFmpeg (кадры + аудиодорожка) ---
def _extract_frames_with_ffmpeg(video_path: str, out_dir: str, max_frames: int = 6) -> List[Tuple[bytes, str]]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return []

    ffprobe_bin = shutil.which("ffprobe")
    duration = 0.0
    if ffprobe_bin:
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    video_path,
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                duration = max(0.0, float(proc.stdout.strip()))
        except Exception:
            duration = 0.0

    if duration > 3.0:
        if max_frames >= 6:
            fracs = [0.10, 0.26, 0.42, 0.58, 0.74, 0.90]
        elif max_frames >= 3:
            fracs = [0.2, 0.5, 0.8]
        else:
            fracs = [0.5]
        timestamps = [round(duration * frac, 2) for frac in fracs]
    else:
        timestamps = [0.5]

    frames: List[Tuple[bytes, str]] = []
    for idx, ts in enumerate(timestamps[:max_frames]):
        out_path = os.path.join(out_dir, f"frame_{idx}.jpg")
        try:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-ss",
                    str(ts),
                    "-i",
                    video_path,
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale='min(1024,iw)':-2",
                    "-q:v",
                    "4",
                    out_path,
                ],
                capture_output=True,
                timeout=15,
            )
            if proc.returncode == 0 and os.path.exists(out_path):
                with open(out_path, "rb") as f:
                    data = f.read()
                if data:
                    frames.append((data, "image/jpeg"))
        except Exception:
            continue
    return frames


def _extract_audio_with_ffmpeg(video_path: str, out_dir: str, max_seconds: int = 90) -> Optional[bytes]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None
    out_path = os.path.join(out_dir, "audio.mp3")
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                video_path,
                "-t",
                str(max_seconds),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "32k",
                out_path,
            ],
            capture_output=True,
            timeout=25,
        )
        if proc.returncode == 0 and os.path.exists(out_path):
            with open(out_path, "rb") as f:
                data = f.read()
            if data and len(data) < 10 * 1024 * 1024:
                return data
    except Exception as exc:
        print(f"[AUDIO EXTRACT ERROR] {exc}")
    return None


# --- Google Lens (SerpAPI) + trace.moe (аниме) + Groq Whisper ---
async def search_google_lens(client: httpx.AsyncClient, img_bytes: bytes) -> List[str]:
    """Ищет реальные совпадения кадра через Google Lens (SerpAPI)."""
    if not SERPAPI_API_KEY or not PUBLIC_BASE_URL:
        return []

    cropped_bytes, mime = await asyncio.to_thread(_crop_center_for_lens, img_bytes)
    public_url = _store_temp_image(cropped_bytes, mime)
    if not public_url:
        return []

    try:
        resp = await client.get(
            "https://serpapi.com/search.json",
            params={
                "engine": "google_lens",
                "url": public_url,
                "api_key": SERPAPI_API_KEY,
                "hl": "ru",
            },
            timeout=25.0,
        )
        if resp.status_code != 200:
            print(f"[LENS ERROR] {resp.status_code}: {resp.text[:200]}")
            return []
        data = resp.json()
        matches: List[str] = []

        # Приоритет кино-источникам
        priority_domains = ("imdb.", "kinopoisk.", "themoviedb.", "wikipedia.", "youtube.", "youtu.be", "reddit.", "fandom.")
        visual = data.get("visual_matches") or []
        sorted_visual = sorted(
            visual,
            key=lambda m: 0 if any(d in (m.get("link") or "").lower() for d in priority_domains) else 1,
        )
        for m in sorted_visual[:10]:
            title = (m.get("title") or "").strip()
            source = (m.get("source") or "").strip()
            if title:
                matches.append(f"{title} ({source})" if source else title)
        return matches
    except Exception as exc:
        print(f"[LENS EXCEPTION] {exc}")
        return []


async def search_trace_moe(client: httpx.AsyncClient, img_bytes: bytes) -> Optional[Dict[str, Any]]:
    """Бесплатный поиск аниме по кадру через trace.moe (без ключа)."""
    try:
        cropped, _ = await asyncio.to_thread(_crop_center_for_lens, img_bytes)
        resp = await client.post(
            "https://api.trace.moe/search?anilistInfo",
            files={"image": ("frame.jpg", cropped, "image/jpeg")},
            timeout=15.0,
        )
        if resp.status_code != 200:
            return None
        results = resp.json().get("result") or []
        if not results:
            return None
        best = results[0]
        sim = float(best.get("similarity") or 0.0)
        if sim < 0.85:
            return None
        anilist = best.get("anilist") or {}
        title_obj = anilist.get("title") or {}
        title = title_obj.get("english") or title_obj.get("romaji") or title_obj.get("native") or ""
        if not title:
            return None
        ep = best.get("episode")
        reason = f"Точное совпадение кадра в trace.moe ({int(sim * 100)}%)"
        if ep:
            reason += f", серия {ep}"
        return {
            "title": title,
            "original_title": title_obj.get("romaji") or title,
            "year": "",
            "media_type": "tv",
            "confidence": "high" if sim >= 0.90 else "medium",
            "reason": reason,
        }
    except Exception as exc:
        print(f"[TRACE.MOE ERROR] {exc}")
        return None


async def transcribe_audio_with_groq(client: httpx.AsyncClient, audio_bytes: bytes) -> str:
    """Расшифровывает речь/диалог из ролика через Groq Whisper API."""
    if not GROQ_API_KEY or not audio_bytes:
        return ""
    try:
        resp = await client.post(
            "https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            data={"model": GROQ_WHISPER_MODEL, "response_format": "text"},
            files={"file": ("audio.mp3", audio_bytes, "audio/mpeg")},
            timeout=30.0,
        )
        if resp.status_code != 200:
            print(f"[WHISPER ERROR] {resp.status_code}: {resp.text[:200]}")
            return ""
        return (resp.text or "").strip()[:1200]
    except Exception as exc:
        print(f"[WHISPER EXCEPTION] {exc}")
        return ""


# --- Gemini File API (просмотр целого видео с движением и звуком) ---
async def _gemini_upload_video(
    client: httpx.AsyncClient, video_bytes: bytes, mime_type: str = "video/mp4"
) -> Optional[Tuple[str, str]]:
    """Возвращает (file_uri, file_name) для удаления после анализа."""
    if not GEMINI_API_KEY or not video_bytes:
        return None
    try:
        start_resp = await client.post(
            f"https://generativelanguage.googleapis.com/upload/v1beta/files?key={GEMINI_API_KEY}",
            headers={
                "X-Goog-Upload-Protocol": "resumable",
                "X-Goog-Upload-Command": "start",
                "X-Goog-Upload-Header-Content-Length": str(len(video_bytes)),
                "X-Goog-Upload-Header-Content-Type": mime_type,
                "Content-Type": "application/json",
            },
            json={"file": {"display_name": "kinobatya_clip.mp4"}},
            timeout=20.0,
        )
        upload_url = start_resp.headers.get("x-goog-upload-url")
        if not upload_url:
            print(f"[GEMINI UPLOAD START ERROR] {start_resp.status_code}: {start_resp.text[:200]}")
            return None

        up_resp = await client.post(
            upload_url,
            headers={
                "Content-Length": str(len(video_bytes)),
                "X-Goog-Upload-Offset": "0",
                "X-Goog-Upload-Command": "upload, finalize",
            },
            content=video_bytes,
            timeout=60.0,
        )
        if up_resp.status_code not in (200, 201):
            print(f"[GEMINI UPLOAD ERROR] {up_resp.status_code}: {up_resp.text[:200]}")
            return None

        file_info = (up_resp.json() or {}).get("file") or {}
        file_name = file_info.get("name") or ""
        file_uri = file_info.get("uri") or ""
        if not file_name or not file_uri:
            return None

        # Ждём, пока Google обработает видео (state == ACTIVE)
        for _ in range(25):
            st = file_info.get("state")
            if st == "ACTIVE":
                return file_uri, file_name
            if st == "FAILED":
                print("[GEMINI FILE FAILED]")
                return None
            await asyncio.sleep(2)
            poll = await client.get(
                f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={GEMINI_API_KEY}",
                timeout=15.0,
            )
            if poll.status_code == 200:
                file_info = poll.json() or {}
        return None
    except Exception as exc:
        print(f"[GEMINI FILE API EXCEPTION] {exc}")
        return None


async def _gemini_delete_file(client: httpx.AsyncClient, file_name: str) -> None:
    if not file_name or not GEMINI_API_KEY:
        return
    try:
        await client.delete(
            f"https://generativelanguage.googleapis.com/v1beta/{file_name}?key={GEMINI_API_KEY}",
            timeout=10.0,
        )
    except Exception:
        pass


# --- Утилиты извлечения из ссылок (TikTok / Instagram / YouTube) ---
def _get_ytdlp_cookiefile() -> Optional[str]:
    """Пишет Netscape cookies.txt из env (YTDLP_COOKIES_B64 или YTDLP_COOKIES_TXT) во временный файл."""
    raw = ""
    if YTDLP_COOKIES_B64:
        try:
            raw = base64.b64decode(YTDLP_COOKIES_B64).decode("utf-8", errors="ignore").strip()
        except Exception:
            print("[COOKIES ERROR] Invalid base64 in YTDLP_COOKIES_B64")
            return None
    elif YTDLP_COOKIES_TXT:
        raw = YTDLP_COOKIES_TXT.replace("\\n", "\n").strip()

    if not raw:
        return None
    cookie_path = "/tmp/ytdlp_cookies.txt"
    try:
        with open(cookie_path, "w", encoding="utf-8") as f:
            f.write(raw + "\n")
        os.chmod(cookie_path, 0o600)
        return cookie_path
    except Exception:
        return None


def _yt_dlp_extract(url: str) -> Dict[str, Any]:
    """Синхронная обёртка для yt-dlp (запускается через asyncio.to_thread)."""
    import yt_dlp

    result: Dict[str, Any] = {
        "title": "",
        "description": "",
        "thumbnail_url": "",
        "comments": [],
        "frames": [],
        "audio_bytes": None,
        "video_bytes": None,
    }
    has_ffmpeg = bool(shutil.which("ffmpeg"))

    with tempfile.TemporaryDirectory() as tmpdir:
        out_tmpl = os.path.join(tmpdir, "clip.%(ext)s")
        cookiefile = _get_ytdlp_cookiefile()
        ydl_opts: Dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "skip_download": not has_ffmpeg,
            "getcomments": True,
            "extractor_args": {
                "youtube": {"max_comments": ["30", "30", "0", "0"]},
            },
            "format": "worst[ext=mp4]/worst/best[filesize<15M]",
            "outtmpl": out_tmpl,
            "socket_timeout": 15,
            "max_filesize": 18 * 1024 * 1024,
        }
        if cookiefile:
            ydl_opts["cookiefile"] = cookiefile
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=has_ffmpeg)
                if not info:
                    return result
                result["title"] = (info.get("title") or "")[:300]
                result["description"] = (info.get("description") or "")[:700]
                result["thumbnail_url"] = info.get("thumbnail") or ""
                raw_comments = info.get("comments") or []
                picked: List[str] = []
                for c in raw_comments:
                    ctext = (c.get("text") or "").strip().replace("\n", " ")
                    if len(ctext) < 3:
                        continue
                    picked.append(ctext[:220])
                    if len(picked) >= 25:
                        break
                result["comments"] = picked

                if has_ffmpeg:
                    video_path = ydl.prepare_filename(info)
                    if os.path.exists(video_path):
                        size = os.path.getsize(video_path)
                        if size <= 18 * 1024 * 1024:
                            with open(video_path, "rb") as vf:
                                result["video_bytes"] = vf.read()
                        result["frames"] = _extract_frames_with_ffmpeg(video_path, tmpdir, max_frames=6)
                        if GROQ_API_KEY:
                            result["audio_bytes"] = _extract_audio_with_ffmpeg(video_path, tmpdir)
        except Exception as exc:
            if has_ffmpeg:
                try:
                    ydl_opts["skip_download"] = True
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        info = ydl.extract_info(url, download=False)
                        if info:
                            result["title"] = (info.get("title") or "")[:300]
                            result["description"] = (info.get("description") or "")[:700]
                            result["thumbnail_url"] = info.get("thumbnail") or ""
                except Exception as inner_exc:
                    print(f"[YTDLP FALLBACK ERROR] {inner_exc}")
            else:
                print(f"[YTDLP ERROR] {exc}")

    return result


def _extract_meta_tag(page_html: str, prop: str) -> str:
    patterns = [
        rf'<meta[^>]+(?:property|name)=["\']{re.escape(prop)}["\'][^>]+content=["\']([^"\']+)["\']',
        rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]+(?:property|name)=["\']{re.escape(prop)}["\']',
    ]
    for pat in patterns:
        m = re.search(pat, page_html, re.IGNORECASE)
        if m:
            return html.unescape(m.group(1)).strip()
    return ""


async def _fallback_extract_preview(client: httpx.AsyncClient, url: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {"title": "", "description": "", "thumbnail_url": ""}
    candidate_urls: List[str] = []

    ig_match = IG_CODE_RE.search(url)
    if ig_match:
        code = ig_match.group(1)
        candidate_urls.append(f"https://www.instagram.com/reel/{code}/embed/captioned/")
        candidate_urls.append(f"https://www.instagram.com/p/{code}/embed/captioned/")
    candidate_urls.append(url)

    for target_url in candidate_urls:
        try:
            resp = await client.get(
                target_url,
                headers=BROWSER_HEADERS,
                follow_redirects=True,
                timeout=15.0,
            )
            if resp.status_code != 200 or not resp.text:
                continue
            page = resp.text

            og_img = _extract_meta_tag(page, "og:image")
            og_title = _extract_meta_tag(page, "og:title")
            og_desc = _extract_meta_tag(page, "og:description")

            if og_img and not out["thumbnail_url"]:
                out["thumbnail_url"] = og_img
            if og_title and not out["title"]:
                out["title"] = og_title[:300]
            if og_desc and not out["description"]:
                out["description"] = og_desc[:700]

            if "embed/captioned" in target_url:
                if not out["thumbnail_url"]:
                    img_m = re.search(
                        r'class="EmbeddedMediaImage"[^>]+src="([^"]+)"',
                        page,
                        re.IGNORECASE,
                    )
                    if not img_m:
                        img_m = re.search(
                            r'<img[^>]+src="(https://[^"]*(?:cdninstagram|fbcdn)[^"]+)"',
                            page,
                            re.IGNORECASE,
                        )
                    if img_m:
                        out["thumbnail_url"] = html.unescape(img_m.group(1)).strip()

                if not out["description"]:
                    cap_m = re.search(
                        r'class="Caption"[^>]*>(.*?)</div>',
                        page,
                        re.IGNORECASE | re.DOTALL,
                    )
                    if cap_m:
                        cap_text = re.sub(r"<[^>]+>", " ", cap_m.group(1))
                        cap_text = html.unescape(re.sub(r"\s+", " ", cap_text)).strip()
                        if cap_text:
                            out["description"] = cap_text[:700]

            if out["thumbnail_url"] or out["description"]:
                break
        except Exception as exc:
            print(f"[FALLBACK PREVIEW ERROR] {target_url}: {exc}")
            continue

    return out



async def _fetch_tiktok_via_tikwm(client: httpx.AsyncClient, url: str) -> Dict[str, Any]:
    """Получает прямое видео MP4, обложку и описание TikTok (включая vt/vm ссылки) через tikwm API."""
    out: Dict[str, Any] = {
        "title": "",
        "description": "",
        "thumbnail_url": "",
        "video_bytes": None,
        "frames": [],
        "audio_bytes": None,
    }
    if "tiktok.com" not in url.lower():
        return out
    try:
        resp = await client.get(
            "https://www.tikwm.com/api/",
            params={"url": url, "hd": "0"},
            headers=BROWSER_HEADERS,
            timeout=15.0,
        )
        if resp.status_code != 200:
            print(f"[TIKWM ERROR] {resp.status_code}")
            return out
        payload = resp.json() or {}
        if payload.get("code") != 0:
            print(f"[TIKWM CODE] {payload.get('code')}: {payload.get('msg')}")
            return out
        data = payload.get("data") or {}
        out["title"] = (data.get("title") or "")[:300]
        out["thumbnail_url"] = data.get("cover") or data.get("origin_cover") or ""
        play_url = data.get("play") or data.get("wmplay") or ""
        if play_url:
            vresp = await client.get(
                play_url,
                headers=BROWSER_HEADERS,
                follow_redirects=True,
                timeout=30.0,
            )
            if vresp.status_code == 200 and vresp.content and len(vresp.content) <= 19 * 1024 * 1024:
                out["video_bytes"] = vresp.content
                if shutil.which("ffmpeg"):
                    with tempfile.TemporaryDirectory() as tmpdir:
                        vpath = os.path.join(tmpdir, "tiktok.mp4")
                        with open(vpath, "wb") as f:
                            f.write(vresp.content)
                        out["frames"] = await asyncio.to_thread(_extract_frames_with_ffmpeg, vpath, tmpdir, 6)
                        if GROQ_API_KEY:
                            out["audio_bytes"] = await asyncio.to_thread(_extract_audio_with_ffmpeg, vpath, tmpdir)
    except Exception as exc:
        print(f"[TIKWM EXCEPTION] {exc}")
    return out

# --- Распознавание через Gemini Vision / File API + обогащение TMDB ---
def _parse_json_from_text(raw: str) -> Dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise


def _build_identification_prompt(
    hint_text: str = "",
    lens_matches: Optional[List[str]] = None,
    transcript: str = "",
    has_video: bool = False,
) -> str:
    intro = (
        "Ты эксперт по кино и сериалам. Внимательно просмотри ВЕСЬ прикреплённый видеоролик "
        "(и кадры, и звук/диалоги) "
        if has_video
        else "Ты эксперт по кино и сериалам. Проанализируй ВСЕ прикреплённые кадры/скриншоты вместе "
        "как один ролик "
    )
    prompt = (
        f"{intro}и определи точный фильм, сериал или мультфильм.\n"
        "Правила точности:\n"
        "1. Сначала проверь совпадения обратного поиска Google Lens (если есть), комментарии, субтитры "
        "и расшифровку речи — это самые надёжные источники.\n"
        "2. Сопоставь ВСЕ кадры одновременно: лица актёров, форму/костюмы, технику, локации и диалоги.\n"
        "3. Не подставляй наугад суперпопулярные фильмы (вроде «Форсажа» или «Оппенгеймера»), "
        "если детали реально не совпадают.\n"
        "4. Если на кадре видна дата выхода или упоминание будущего фильма — сохрани точное название и год.\n"
        "5. Честно оцени confidence: high — уверен по прямому совпадению (Lens/комментарии/диалог/узнаваемая сцена), "
        "medium — похоже, но есть сомнения, low — предположение.\n"
        "Верни СТРОГО валидный JSON без лишнего текста в формате:\n"
        "{\n"
        '  "candidates": [\n'
        "    {\n"
        '      "title": "Русское или украинское название",\n'
        '      "original_title": "Оригинальное название (если известно)",\n'
        '      "year": "YYYY или пустая строка",\n'
        '      "media_type": "movie" | "tv",\n'
        '      "confidence": "high" | "medium" | "low",\n'
        '      "reason": "Коротко (1 предложение): на основании чего узнал (Lens, реплика, актёр, сцена)"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Дай от 1 до 3 самых вероятных вариантов (от самого точного к запасному). "
        'Если определить невозможно, верни {"candidates": []}.'
    )
    if lens_matches:
        prompt += "\n\nСовпадения обратного поиска Google Lens по кадру:\n" + "\n".join(
            f"- {m}" for m in lens_matches[:10]
        )
    if transcript.strip():
        prompt += f"\n\nРасшифровка речи из ролика (Whisper):\n{transcript.strip()[:1200]}"
    if hint_text.strip():
        prompt += f"\n\nТекстовая подсказка / описание / комментарии:\n{hint_text.strip()[:1600]}"
    return prompt


async def identify_with_gemini(
    client: httpx.AsyncClient,
    images: List[Tuple[bytes, str]],
    hint_text: str = "",
    lens_matches: Optional[List[str]] = None,
    transcript: str = "",
    video_file_uri: str = "",
    video_mime: str = "video/mp4",
) -> Dict[str, Any]:
    if not GEMINI_API_KEY:
        return {"error": "missing_gemini_key", "candidates": []}

    prompt = _build_identification_prompt(
        hint_text=hint_text,
        lens_matches=lens_matches,
        transcript=transcript,
        has_video=bool(video_file_uri),
    )

    parts: List[Dict[str, Any]] = [{"text": prompt}]
    if video_file_uri:
        parts.append({"file_data": {"mime_type": video_mime, "file_uri": video_file_uri}})
    else:
        for img_bytes, _ in images[:6]:
            comp_bytes, comp_mime = await asyncio.to_thread(_compress_image, img_bytes, 1024, 82)
            parts.append(
                {
                    "inline_data": {
                        "mime_type": comp_mime,
                        "data": base64.b64encode(comp_bytes).decode("ascii"),
                    }
                }
            )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    )
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }

    try:
        resp = await client.post(url, json=payload, timeout=60.0)
    except httpx.TimeoutException:
        return {"error": "timeout", "candidates": []}
    except Exception as exc:
        print(f"[GEMINI NETWORK ERROR] {exc}")
        return {"error": "network_error", "candidates": []}

    if resp.status_code != 200:
        print(f"[GEMINI ERROR] {resp.status_code}: {resp.text[:300]}")
        return {"error": f"gemini_http_{resp.status_code}", "candidates": []}

    data = resp.json()
    try:
        text_out = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = _parse_json_from_text(text_out)
        candidates = parsed.get("candidates") or []
        return {"error": None, "candidates": candidates[:3]}
    except Exception as exc:
        print(f"[GEMINI PARSE ERROR] {exc}")
        return {"error": "gemini_parse_error", "candidates": []}


async def enrich_with_tmdb(
    client: httpx.AsyncClient, candidate: Dict[str, Any]
) -> Dict[str, Any]:
    out = dict(candidate)
    out.setdefault("title", "Неизвестно")
    out.setdefault("original_title", "")
    out.setdefault("year", "")
    out.setdefault("media_type", "movie")
    out.setdefault("confidence", "medium")
    out.setdefault("reason", "")
    out.setdefault("tmdb_id", "")
    out.setdefault("rating", None)
    out.setdefault("overview", "")
    out.setdefault("poster_url", "")

    if not TMDB_API_KEY:
        return out

    search_queries = [out["original_title"], out["title"]]
    search_queries = [q.strip() for q in search_queries if q and q.strip()]
    if not search_queries:
        return out

    media_type = "tv" if out.get("media_type") == "tv" else "movie"
    year_str = str(out.get("year") or "").strip()

    for query in search_queries:
        params: Dict[str, Any] = {
            "api_key": TMDB_API_KEY,
            "query": query,
            "language": TMDB_LANG,
            "include_adult": "false",
        }
        if year_str.isdigit() and len(year_str) == 4:
            params["year" if media_type == "movie" else "first_air_date_year"] = year_str

        try:
            resp = await client.get(
                f"https://api.themoviedb.org/3/search/{media_type}",
                params=params,
                timeout=12.0,
            )
            if resp.status_code != 200:
                continue
            results = resp.json().get("results") or []
            if not results:
                continue

            item = results[0]
            out["tmdb_id"] = str(item.get("id") or "")
            out["title"] = item.get("title") or item.get("name") or out["title"]
            out["original_title"] = (
                item.get("original_title") or item.get("original_name") or out["original_title"]
            )
            date_val = item.get("release_date") or item.get("first_air_date") or ""
            if date_val:
                out["year"] = date_val[:4]
            vote = item.get("vote_average")
            if isinstance(vote, (int, float)) and vote > 0:
                out["rating"] = round(vote, 1)
            out["overview"] = (item.get("overview") or "")[:350]
            poster_path = item.get("poster_path")
            if poster_path:
                out["poster_url"] = f"https://image.tmdb.org/t/p/w500{poster_path}"
            break
        except Exception as exc:
            print(f"[TMDB ERROR] {exc}")
            continue

    return out



# --- Постоянное меню и подборки фильмов (Шаг 1) ---
MAIN_REPLY_KEYBOARD = {
    "keyboard": [
        [{"text": "🎲 Подбор на вечер"}, {"text": "🔥 Новинки"}],
        [{"text": "🎭 Жанры"}, {"text": "📌 Закладки"}],
    ],
    "resize_keyboard": True,
    "is_persistent": True,
}

MOOD_GENRES: Dict[str, Tuple[str, str]] = {
    "laugh": ("😂 Посмеяться", "35"),
    "action": ("💥 Экшен", "28,12"),
    "think": ("🧠 Подумать", "878,9648,18"),
    "thrill": ("😱 Нервы", "53,27"),
    "cozy": ("❤️ Уютный вечер", "10749,35,10751"),
    "any": ("🎲 Случайный хит", ""),
}

GENRE_BUTTONS: List[Tuple[str, str]] = [
    ("😂 Комедия", "35"),
    ("💥 Боевик", "28"),
    ("🚀 Фантастика", "878"),
    ("🕵️ Детектив", "9648"),
    ("🎭 Драма", "18"),
    ("😱 Ужасы", "27"),
    ("🔪 Триллер", "53"),
    ("🎨 Мультфильм", "16"),
]


async def tmdb_discover_one(
    client: httpx.AsyncClient, genre_ids: str = ""
) -> Optional[Dict[str, Any]]:
    if not TMDB_API_KEY:
        return None
    page = random.randint(1, 4)
    params: Dict[str, Any] = {
        "api_key": TMDB_API_KEY,
        "language": TMDB_LANG,
        "sort_by": "popularity.desc",
        "include_adult": "false",
        "vote_count.gte": "250",
        "vote_average.gte": "6.5",
        "page": str(page),
    }
    if genre_ids:
        params["with_genres"] = genre_ids
    try:
        resp = await client.get(
            "https://api.themoviedb.org/3/discover/movie", params=params, timeout=12.0
        )
        if resp.status_code != 200:
            return None
        results = resp.json().get("results") or []
        if not results:
            params["page"] = "1"
            resp = await client.get(
                "https://api.themoviedb.org/3/discover/movie", params=params, timeout=12.0
            )
            results = resp.json().get("results") or [] if resp.status_code == 200 else []
        if not results:
            return None
        item = random.choice(results)
        date_val = item.get("release_date") or ""
        poster = item.get("poster_path")
        return {
            "tmdb_id": str(item.get("id") or ""),
            "title": item.get("title") or "Без названия",
            "original_title": item.get("original_title") or "",
            "year": date_val[:4] if date_val else "",
            "media_type": "movie",
            "rating": round(item["vote_average"], 1) if item.get("vote_average") else None,
            "overview": (item.get("overview") or "")[:360],
            "poster_url": f"https://image.tmdb.org/t/p/w500{poster}" if poster else "",
        }
    except Exception as exc:
        print(f"[TMDB DISCOVER ERROR] {exc}")
        return None


async def tmdb_trending_list(client: httpx.AsyncClient, limit: int = 5) -> List[Dict[str, Any]]:
    if not TMDB_API_KEY:
        return []
    try:
        resp = await client.get(
            "https://api.themoviedb.org/3/trending/movie/week",
            params={"api_key": TMDB_API_KEY, "language": TMDB_LANG},
            timeout=12.0,
        )
        if resp.status_code != 200:
            return []
        results = (resp.json().get("results") or [])[:limit]
        items: List[Dict[str, Any]] = []
        for it in results:
            date_val = it.get("release_date") or ""
            items.append(
                {
                    "tmdb_id": str(it.get("id") or ""),
                    "title": it.get("title") or "Без названия",
                    "year": date_val[:4] if date_val else "",
                    "media_type": "movie",
                    "rating": round(it["vote_average"], 1) if it.get("vote_average") else None,
                }
            )
        return items
    except Exception as exc:
        print(f"[TMDB TRENDING ERROR] {exc}")
        return []


async def send_mood_menu(client: httpx.AsyncClient, chat_id: int) -> None:
    rows = [
        [
            {"text": MOOD_GENRES["laugh"][0], "callback_data": "mood:laugh"},
            {"text": MOOD_GENRES["action"][0], "callback_data": "mood:action"},
        ],
        [
            {"text": MOOD_GENRES["think"][0], "callback_data": "mood:think"},
            {"text": MOOD_GENRES["thrill"][0], "callback_data": "mood:thrill"},
        ],
        [
            {"text": MOOD_GENRES["cozy"][0], "callback_data": "mood:cozy"},
            {"text": MOOD_GENRES["any"][0], "callback_data": "mood:any"},
        ],
    ]
    await tg_send_message(
        client,
        chat_id,
        "<b>Какое настроение на вечер?</b> Выбери — подберу отличный фильм:",
        reply_markup={"inline_keyboard": rows},
    )


async def send_genres_menu(client: httpx.AsyncClient, chat_id: int) -> None:
    rows = []
    for i in range(0, len(GENRE_BUTTONS), 2):
        pair = GENRE_BUTTONS[i : i + 2]
        rows.append([{"text": label, "callback_data": f"genre:{gid}"} for label, gid in pair])
    await tg_send_message(
        client,
        chat_id,
        "<b>Выбери жанр:</b>",
        reply_markup={"inline_keyboard": rows},
    )


async def send_picked_movie_card(
    client: httpx.AsyncClient, chat_id: int, movie: Optional[Dict[str, Any]], retry_cb: str
) -> None:
    if not movie:
        await tg_send_message(
            client,
            chat_id,
            "Не удалось получить подборку от TMDB. Проверь, что переменная <code>TMDB_API_KEY</code> задана на Railway.",
        )
        return
    save_id = save_pending_item(movie["title"], movie.get("media_type", "movie"), movie.get("tmdb_id", ""))
    year = f" ({movie['year']})" if movie.get("year") else ""
    rating = f" · ⭐ {movie['rating']}/10" if movie.get("rating") else ""
    lines = [f"<b>{movie['title']}{year}</b>{rating}"]
    if movie.get("original_title") and movie["original_title"] != movie["title"]:
        lines.append(f"<i>{movie['original_title']}</i>")
    if movie.get("overview"):
        lines.append(f"\n{movie['overview']}")
    caption = "\n".join(lines)

    kb = [
        [
            {"text": "➕ В закладки", "callback_data": f"save:{save_id}"},
            {"text": "🔄 Ещё вариант", "callback_data": retry_cb},
        ]
    ]
    if movie.get("tmdb_id"):
        kb.append(
            [
                {"text": "🎯 Похожие", "callback_data": f"sim:movie:{movie['tmdb_id']}"},
                {"text": "📺 Де подивитися", "callback_data": f"watch:movie:{movie['tmdb_id']}"},
            ]
        )
        kb.append(
            [
                {"text": "🎬 Открыть на TMDB", "url": f"https://www.themoviedb.org/movie/{movie['tmdb_id']}"},
            ]
        )

    sent = False
    if movie.get("poster_url"):
        sent = await tg_send_photo(client, chat_id, movie["poster_url"], caption, reply_markup={"inline_keyboard": kb})
    if not sent:
        await tg_send_message(client, chat_id, caption, reply_markup={"inline_keyboard": kb})


async def send_trending(client: httpx.AsyncClient, chat_id: int) -> None:
    items = await tmdb_trending_list(client, limit=5)
    if not items:
        await tg_send_message(
            client,
            chat_id,
            "Не удалось загрузить новинки. Проверь, что <code>TMDB_API_KEY</code> задан на Railway.",
        )
        return
    lines = ["<b>🔥 Популярные новинки недели:</b>"]
    btn_row: List[Dict[str, str]] = []
    for idx, it in enumerate(items, start=1):
        year = f" ({it['year']})" if it.get("year") else ""
        rating = f" · ⭐ {it['rating']}" if it.get("rating") else ""
        lines.append(f"{idx}. <b>{it['title']}{year}</b>{rating}")
        sid = save_pending_item(it["title"], "movie", it.get("tmdb_id", ""))
        btn_row.append({"text": f"➕ {idx}", "callback_data": f"save:{sid}"})
    lines.append("\n<i>Нажми кнопку ниже, чтобы сохранить в закладки:</i>")
    await tg_send_message(
        client,
        chat_id,
        "\n".join(lines),
        reply_markup={"inline_keyboard": [btn_row]},
    )


async def send_watchlist_menu(client: httpx.AsyncClient, chat_id: int, tg_id: int) -> None:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, title, watched FROM watchlist WHERE telegram_id = ? ORDER BY id DESC LIMIT 12",
            (tg_id,),
        ).fetchall()
    if not rows:
        await tg_send_message(
            client,
            chat_id,
            "Список «Смотреть позже» пока пуст.\n"
            "Нажми <b>«🎲 Подбор на вечер»</b>, <b>«🔥 Новинки»</b> или добавь вручную: <code>/add Дюна</code>",
            reply_markup=MAIN_REPLY_KEYBOARD,
        )
        return
    lines = ["<b>📌 Твои закладки:</b>"]
    kb: List[List[Dict[str, str]]] = []
    for idx, r in enumerate(rows, start=1):
        mark = "✅" if r["watched"] else "▫️"
        lines.append(f"{idx}. {mark} {r['title']}")
        toggle_label = "↩️" if r["watched"] else "✅"
        kb.append(
            [
                {"text": f"{toggle_label} {idx}. {r['title'][:20]}", "callback_data": f"wl_tog:{r['id']}"},
                {"text": f"🗑 {idx}", "callback_data": f"wl_del:{r['id']}"},
            ]
        )
    await tg_send_message(
        client,
        chat_id,
        "\n".join(lines),
        reply_markup={"inline_keyboard": kb},
    )

async def run_frame_identification(
    client: httpx.AsyncClient,
    images: List[Tuple[bytes, str]],
    hint_text: str = "",
    audio_bytes: Optional[bytes] = None,
    video_bytes: Optional[bytes] = None,
    is_anime_hint: bool = False,
) -> Dict[str, Any]:
    sources_used: List[str] = []

    # 1. Аниме через бесплатный trace.moe (если пользователь указал «аниме» или /anime)
    if is_anime_hint and images:
        anime_hit = await search_trace_moe(client, images[0][0])
        if anime_hit:
            enriched = await enrich_with_tmdb(client, anime_hit)
            return {"error": None, "candidates": [enriched], "sources_used": ["trace.moe"]}

    # 2. Обратный поиск Google Lens (берём самый информативный первый кадр)
    lens_matches: List[str] = []
    if images and SERPAPI_API_KEY and PUBLIC_BASE_URL:
        lens_matches = await search_google_lens(client, images[0][0])
        if lens_matches:
            sources_used.append("Google Lens")

    # 3. Расшифровка речи из ролика через Groq Whisper
    transcript = ""
    if audio_bytes and GROQ_API_KEY:
        transcript = await transcribe_audio_with_groq(client, audio_bytes)
        if transcript:
            sources_used.append("Whisper")

    # 4. Если есть целое видео -> пробуем Gemini File API (смотрит видео + звук целиком!)
    uploaded_name = ""
    video_file_uri = ""
    if video_bytes and GEMINI_API_KEY:
        up = await _gemini_upload_video(client, video_bytes, "video/mp4")
        if up:
            video_file_uri, uploaded_name = up
            sources_used.append("Gemini Video")

    try:
        res = await identify_with_gemini(
            client,
            images=images,
            hint_text=hint_text,
            lens_matches=lens_matches,
            transcript=transcript,
            video_file_uri=video_file_uri,
        )
    finally:
        if uploaded_name:
            await _gemini_delete_file(client, uploaded_name)

    if res["error"]:
        return {**res, "sources_used": sources_used}

    if not video_file_uri and images:
        sources_used.append("Gemini Vision")

    enriched = []
    for cand in res["candidates"]:
        enriched.append(await enrich_with_tmdb(client, cand))
    return {
        "error": None,
        "candidates": enriched,
        "sources_used": sources_used,
        "debug": {
            "frames": len(images),
            "has_video": bool(video_bytes),
            "has_audio": bool(audio_bytes),
            "lens_hits": len(lens_matches),
            "transcript_len": len(transcript),
        },
    }


def save_pending_url(url: str) -> str:
    now = int(time.time())
    url_id = secrets.token_hex(6)
    with get_db() as conn:
        conn.execute("DELETE FROM pending_urls WHERE created_at < ?", (now - 172800,))
        conn.execute(
            "INSERT INTO pending_urls (url_id, url, created_at) VALUES (?, ?, ?)",
            (url_id, url[:1000], now),
        )
        conn.commit()
    return url_id


def get_pending_url(url_id: str) -> Optional[str]:
    with get_db() as conn:
        row = conn.execute("SELECT url FROM pending_urls WHERE url_id = ?", (url_id,)).fetchone()
        return row["url"] if row else None


async def tmdb_recommendations(
    client: httpx.AsyncClient, tmdb_id: str, media_type: str = "movie", limit: int = 5
) -> List[Dict[str, Any]]:
    if not TMDB_API_KEY or not tmdb_id:
        return []
    mtype = "tv" if media_type == "tv" else "movie"
    try:
        resp = await client.get(
            f"https://api.themoviedb.org/3/{mtype}/{tmdb_id}/recommendations",
            params={"api_key": TMDB_API_KEY, "language": TMDB_LANG},
            timeout=12.0,
        )
        results = (resp.json().get("results") or []) if resp.status_code == 200 else []
        if not results:
            resp = await client.get(
                f"https://api.themoviedb.org/3/{mtype}/{tmdb_id}/similar",
                params={"api_key": TMDB_API_KEY, "language": TMDB_LANG},
                timeout=12.0,
            )
            results = (resp.json().get("results") or []) if resp.status_code == 200 else []
        items: List[Dict[str, Any]] = []
        for it in results[:limit]:
            date_val = it.get("release_date") or it.get("first_air_date") or ""
            items.append(
                {
                    "tmdb_id": str(it.get("id") or ""),
                    "title": it.get("title") or it.get("name") or "Без названия",
                    "year": date_val[:4] if date_val else "",
                    "media_type": mtype,
                    "rating": round(it["vote_average"], 1) if it.get("vote_average") else None,
                }
            )
        return items
    except Exception as exc:
        print(f"[TMDB REC ERROR] {exc}")
        return []


async def send_similar_movies(
    client: httpx.AsyncClient, chat_id: int, tmdb_id: str, media_type: str = "movie"
) -> None:
    items = await tmdb_recommendations(client, tmdb_id, media_type, limit=5)
    if not items:
        await tg_send_message(client, chat_id, "Не нашёл похожих фильмов для этой карточки.")
        return
    lines = ["<b>🎯 Похожие фильмы / сериалы:</b>"]
    btn_row: List[Dict[str, str]] = []
    for idx, it in enumerate(items, start=1):
        year = f" ({it['year']})" if it.get("year") else ""
        rating = f" · ⭐ {it['rating']}" if it.get("rating") else ""
        lines.append(f"{idx}. <b>{it['title']}{year}</b>{rating}")
        sid = save_pending_item(it["title"], it["media_type"], it.get("tmdb_id", ""))
        btn_row.append({"text": f"➕ {idx}", "callback_data": f"save:{sid}"})
    lines.append("\n<i>Нажми кнопку ниже, чтобы добавить в закладки:</i>")
    await tg_send_message(
        client,
        chat_id,
        "\n".join(lines),
        reply_markup={"inline_keyboard": [btn_row]},
    )


async def send_watch_providers(
    client: httpx.AsyncClient, chat_id: int, tmdb_id: str, media_type: str = "movie"
) -> None:
    if not TMDB_API_KEY or not tmdb_id:
        await tg_send_message(client, chat_id, "Не удалось загрузить данные о платформах (TMDB).")
        return
    mtype = "tv" if media_type == "tv" else "movie"
    try:
        resp = await client.get(
            f"https://api.themoviedb.org/3/{mtype}/{tmdb_id}/watch/providers",
            params={"api_key": TMDB_API_KEY},
            timeout=12.0,
        )
        if resp.status_code != 200:
            await tg_send_message(client, chat_id, "Не удалось получить список сервисов от TMDB.")
            return
        all_results = (resp.json() or {}).get("results") or {}
        region_data = all_results.get(TMDB_REGION) or {}
        if not region_data:
            fallback_url = f"https://www.themoviedb.org/{mtype}/{tmdb_id}/watch"
            await tg_send_message(
                client,
                chat_id,
                f"Для регіону <b>{TMDB_REGION}</b> офіційних майданчиків у базі TMDB поки не знайдено.",
                reply_markup={"inline_keyboard": [[{"text": "🔎 Перевірити на TMDB", "url": fallback_url}]]},
            )
            return

        def _names(key: str) -> List[str]:
            arr = region_data.get(key) or []
            seen = []
            for p in arr:
                n = (p.get("provider_name") or "").strip()
                if n and n not in seen:
                    seen.append(n)
            return seen

        lines = [f"<b>📺 Де подивитися ({TMDB_REGION}):</b>"]
        flat = _names("flatrate")
        free = _names("free") + [x for x in _names("ads") if x not in _names("free")]
        rent = _names("rent")
        buy = _names("buy")

        if free:
            lines.append("• <b>Безкоштовно:</b> " + ", ".join(free))
        if flat:
            lines.append("• <b>За підпискою:</b> " + ", ".join(flat))
        if rent:
            lines.append("• <b>Прокат:</b> " + ", ".join(rent))
        if buy:
            lines.append("• <b>Покупка:</b> " + ", ".join(buy))

        if len(lines) == 1:
            lines.append("Прямі сервіси не вказані, але можна перевірити сторінку нижче.")

        watch_link = region_data.get("link") or f"https://www.themoviedb.org/{mtype}/{tmdb_id}/watch"
        await tg_send_message(
            client,
            chat_id,
            "\n".join(lines),
            reply_markup={"inline_keyboard": [[{"text": "🎬 Відкрити сторінку перегляду", "url": watch_link}]]},
        )
    except Exception as exc:
        print(f"[TMDB WATCH ERROR] {exc}")
        await tg_send_message(client, chat_id, "Помилка під час перевірки сервісів перегляду.")

def _download_media_sync(url: str, audio_only: bool = False) -> Tuple[Optional[bytes], str, str]:
    """Скачивает короткое видео (до 48 МБ) или вытаскивает MP3 через yt-dlp + ffmpeg."""
    import yt_dlp

    cookiefile = _get_ytdlp_cookiefile()
    with tempfile.TemporaryDirectory() as tmpdir:
        out_tmpl = os.path.join(tmpdir, "dl.%(ext)s")
        ydl_opts: Dict[str, Any] = {
            "quiet": True,
            "no_warnings": True,
            "noplaylist": True,
            "outtmpl": out_tmpl,
            "socket_timeout": 20,
            "max_filesize": 48 * 1024 * 1024,
            "format": "bestaudio/best" if audio_only else "best[ext=mp4][filesize<48M]/worst[ext=mp4]/best[filesize<48M]",
        }
        if cookiefile:
            ydl_opts["cookiefile"] = cookiefile
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                if not info:
                    return None, "", "empty"
                title = (info.get("title") or "media")[:60]
                src_path = ydl.prepare_filename(info)
                if not os.path.exists(src_path):
                    files = [os.path.join(tmpdir, f) for f in os.listdir(tmpdir)]
                    src_path = files[0] if files else ""
                if not src_path or not os.path.exists(src_path):
                    return None, title, "missing"

                if audio_only:
                    ffmpeg_bin = shutil.which("ffmpeg")
                    if not ffmpeg_bin:
                        return None, title, "no_ffmpeg"
                    mp3_path = os.path.join(tmpdir, "audio.mp3")
                    proc = subprocess.run(
                        [
                            ffmpeg_bin,
                            "-y",
                            "-i",
                            src_path,
                            "-vn",
                            "-acodec",
                            "libmp3lame",
                            "-b:a",
                            "128k",
                            mp3_path,
                        ],
                        capture_output=True,
                        timeout=45,
                    )
                    if proc.returncode != 0 or not os.path.exists(mp3_path):
                        return None, title, "ffmpeg_fail"
                    size = os.path.getsize(mp3_path)
                    if size > 48 * 1024 * 1024:
                        return None, title, "too_big"
                    with open(mp3_path, "rb") as f:
                        return f.read(), title, "ok"

                size = os.path.getsize(src_path)
                if size > 48 * 1024 * 1024:
                    return None, title, "too_big"
                with open(src_path, "rb") as f:
                    return f.read(), title, "ok"
        except Exception as exc:
            print(f"[MEDIA DL ERROR] {exc}")
            return None, "", "blocked"


async def tg_send_video_bytes(
    client: httpx.AsyncClient, chat_id: int, data: bytes, filename: str, caption: str = ""
) -> bool:
    resp = await client.post(
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendVideo",
        data={"chat_id": str(chat_id), "caption": caption[:1000]},
        files={"video": (filename, data, "video/mp4")},
        timeout=90.0,
    )
    return resp.status_code == 200


async def tg_send_audio_bytes(
    client: httpx.AsyncClient, chat_id: int, data: bytes, filename: str, title: str = ""
) -> bool:
    resp = await client.post(
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendAudio",
        data={"chat_id": str(chat_id), "title": title[:60]},
        files={"audio": (filename, data, "audio/mpeg")},
        timeout=90.0,
    )
    return resp.status_code == 200

# --- Telegram Bot (long-polling) ---
async def tg_send_message(
    client: httpx.AsyncClient,
    chat_id: int,
    text: str,
    reply_markup: Optional[Dict[str, Any]] = None,
) -> None:
    if not BOT_TOKEN:
        return
    payload: Dict[str, Any] = {
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup
    await client.post(
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
        json=payload,
        timeout=15.0,
    )


async def tg_send_photo(
    client: httpx.AsyncClient,
    chat_id: int,
    photo_url: str,
    caption: str,
    reply_markup: Optional[Dict[str, Any]] = None,
) -> bool:
    if not BOT_TOKEN or not photo_url:
        return False
    payload: Dict[str, Any] = {
        "chat_id": chat_id,
        "photo": photo_url,
        "caption": caption[:1024],
        "parse_mode": "HTML",
    }
    if reply_markup:
        payload["reply_markup"] = reply_markup
    resp = await client.post(
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
        json=payload,
        timeout=20.0,
    )
    return resp.status_code == 200


async def tg_answer_callback(
    client: httpx.AsyncClient, callback_id: str, text: str, show_alert: bool = False
) -> None:
    if not BOT_TOKEN:
        return
    await client.post(
        f"https://api.telegram.org/bot{BOT_TOKEN}/answerCallbackQuery",
        json={
            "callback_query_id": callback_id,
            "text": text[:200],
            "show_alert": show_alert,
        },
        timeout=10.0,
    )


async def tg_download_file(client: httpx.AsyncClient, file_id: str) -> Optional[Tuple[bytes, str]]:
    resp = await client.get(
        f"https://api.telegram.org/bot{BOT_TOKEN}/getFile",
        params={"file_id": file_id},
        timeout=15.0,
    )
    if resp.status_code != 200:
        return None
    file_path = (resp.json().get("result") or {}).get("file_path")
    if not file_path:
        return None

    dl = await client.get(
        f"https://api.telegram.org/file/bot{BOT_TOKEN}/{file_path}",
        timeout=40.0,
    )
    if dl.status_code != 200:
        return None

    ext = os.path.splitext(file_path)[1].lower()
    mime = "image/jpeg"
    if ext == ".png":
        mime = "image/png"
    elif ext == ".webp":
        mime = "image/webp"
    elif ext in (".mp4", ".mov", ".mkv"):
        mime = "video/mp4"
    return dl.content, mime


def _format_candidate_caption(
    item: Dict[str, Any], index: int = 1, sources_used: Optional[List[str]] = None
) -> str:
    kind = "Сериал" if item.get("media_type") == "tv" else "Фильм"
    year = f" ({item['year']})" if item.get("year") else ""
    rating = f"⭐ {item['rating']}/10" if item.get("rating") else ""
    conf_map = {"high": "высокая", "medium": "средняя", "low": "низкая"}
    conf = conf_map.get(item.get("confidence", "medium"), "средняя")

    lines = [f"<b>{index}. {item.get('title', 'Без названия')}{year}</b>"]
    meta_parts = [kind]
    if rating:
        meta_parts.append(rating)
    meta_parts.append(f"уверенность: {conf}")
    lines.append(" · ".join(meta_parts))

    if item.get("original_title") and item["original_title"] != item.get("title"):
        lines.append(f"<i>{item['original_title']}</i>")
    if sources_used:
        lines.append(f"<i>Источники: {', '.join(sources_used)}</i>")
    if item.get("reason"):
        lines.append(f"\n🔎 {item['reason']}")
    if item.get("overview"):
        lines.append(f"\n{item['overview']}")
    return "\n".join(lines)


async def send_identification_results(
    client: httpx.AsyncClient, chat_id: int, result: Dict[str, Any]
) -> None:
    err = result.get("error")
    if err == "missing_gemini_key":
        await tg_send_message(
            client,
            chat_id,
            "Поиск по кадрам ещё не активирован: добавь <code>GEMINI_API_KEY</code> в Railway → Variables.",
        )
        return
    if err == "gemini_http_429":
        await tg_send_message(
            client,
            chat_id,
            "Слишком много запросов к Gemini за минуту (лимит 429). Подожди 15–20 секунд и попробуй снова.",
        )
        return
    if err == "timeout":
        await tg_send_message(
            client,
            chat_id,
            "Сервис ИИ отвечал слишком долго (таймаут). Попробуй ещё раз или пришли 1–3 кадра.",
        )
        return
    if err:
        await tg_send_message(
            client,
            chat_id,
            f"Не удалось распознать кадр (код: <code>{err}</code>). Попробуй ещё раз чуть позже.",
        )
        return

    candidates = result.get("candidates") or []
    sources_used = result.get("sources_used") or []
    if not candidates:
        dbg = result.get("debug") or {}
        info_line = (
            f"Получено: кадров={dbg.get('frames', 0)}, "
            f"видео={'да' if dbg.get('has_video') else 'нет'}, "
            f"звук={'да' if dbg.get('has_audio') else 'нет'}, "
            f"Lens={dbg.get('lens_hits', 0)}"
        )
        await tg_send_message(
            client,
            chat_id,
            "Не смог уверенно определить фильм по этому ролику/кадру.\n"
            f"<i>({info_line})</i>\n"
            "Если кадров и видео «нет» — площадка заблокировала скачивание. "
            "Пришли сам <b>видеофайл</b> или <b>скриншот</b> кадра!",
        )
        return

    best = candidates[0]
    best_save_id = save_pending_item(
        best.get("title", ""), best.get("media_type", "movie"), best.get("tmdb_id", "")
    )
    keyboard = [[{"text": "➕ В закладки", "callback_data": f"save:{best_save_id}"}]]
    if best.get("tmdb_id"):
        media_slug = "tv" if best.get("media_type") == "tv" else "movie"
        keyboard[0].append(
            {
                "text": "🎯 Похожие",
                "callback_data": f"sim:{media_slug}:{best['tmdb_id']}",
            }
        )
        keyboard.append(
            [
                {
                    "text": "📺 Де подивитися",
                    "callback_data": f"watch:{media_slug}:{best['tmdb_id']}",
                },
                {
                    "text": "🎬 TMDB",
                    "url": f"https://www.themoviedb.org/{media_slug}/{best['tmdb_id']}",
                },
            ]
        )
    reply_markup = {"inline_keyboard": keyboard}

    caption = _format_candidate_caption(best, index=1, sources_used=sources_used)
    sent_photo = False
    if best.get("poster_url"):
        sent_photo = await tg_send_photo(
            client, chat_id, best["poster_url"], caption, reply_markup=reply_markup
        )
    if not sent_photo:
        await tg_send_message(client, chat_id, caption, reply_markup=reply_markup)

    if len(candidates) > 1:
        extra_lines = ["<b>Другие возможные варианты:</b>"]
        extra_buttons = []
        for idx, cand in enumerate(candidates[1:], start=2):
            year = f" ({cand['year']})" if cand.get("year") else ""
            rating = f" · ⭐ {cand['rating']}" if cand.get("rating") else ""
            extra_lines.append(f"{idx}. <b>{cand.get('title', 'Без названия')}{year}</b>{rating}")
            if cand.get("reason"):
                extra_lines.append(f"   <i>{cand['reason']}</i>")
            sid = save_pending_item(
                cand.get("title", ""), cand.get("media_type", "movie"), cand.get("tmdb_id", "")
            )
            btn_title = (cand.get("title") or "Фильм")[:28]
            extra_buttons.append(
                [{"text": f"➕ {idx}. {btn_title}", "callback_data": f"save:{sid}"}]
            )

        if best.get("confidence") != "high":
            extra_lines.append(
                "\n<i>💡 Не уверен на 100%. Если есть видеофайл или скрин комментариев — точность будет намного выше.</i>"
            )
        await tg_send_message(
            client,
            chat_id,
            "\n".join(extra_lines),
            reply_markup={"inline_keyboard": extra_buttons},
        )
    elif best.get("confidence") != "high":
        await tg_send_message(
            client,
            chat_id,
            "<i>💡 Не уверен на 100%. Если есть короткий видеофайл или скрин комментариев — пришли, определю точнее.</i>",
        )


async def handle_callback_query(client: httpx.AsyncClient, cb: dict) -> None:
    cb_id = cb.get("id")
    data = cb.get("data") or ""
    sender = cb.get("from") or {}
    tg_id = int(sender.get("id", 0))
    if not cb_id or not tg_id:
        return

    upsert_user(tg_id, sender.get("username") or "", sender.get("first_name") or "Друг")

    if data.startswith("save:"):
        save_id = data.split(":", 1)[1].strip()
        with get_db() as conn:
            row = conn.execute(
                "SELECT title, media_type, tmdb_id FROM pending_saves WHERE save_id = ?",
                (save_id,),
            ).fetchone()
        if not row:
            await tg_answer_callback(client, cb_id, "Кнопка устарела. Найди фильм заново.", show_alert=True)
            return

        added = add_watchlist_item(tg_id, row["title"], row["media_type"], row["tmdb_id"])
        if added:
            await tg_answer_callback(client, cb_id, f"Добавлено: {row['title']} ✅")
        else:
            await tg_answer_callback(client, cb_id, f"«{row['title']}» уже в закладках!")
        return

    msg = cb.get("message") or {}
    chat_id = (msg.get("chat") or {}).get("id") or tg_id

    if data.startswith("mood:"):
        mood_key = data.split(":", 1)[1].strip()
        _, genre_ids = MOOD_GENRES.get(mood_key, MOOD_GENRES["any"])
        await tg_answer_callback(client, cb_id, "Подбираю...")
        movie = await tmdb_discover_one(client, genre_ids)
        await send_picked_movie_card(client, chat_id, movie, retry_cb=f"mood:{mood_key}")
        return

    if data.startswith("genre:"):
        genre_ids = data.split(":", 1)[1].strip()
        await tg_answer_callback(client, cb_id, "Ищу фильм...")
        movie = await tmdb_discover_one(client, genre_ids)
        await send_picked_movie_card(client, chat_id, movie, retry_cb=f"genre:{genre_ids}")
        return

    if data.startswith("wl_tog:"):
        try:
            item_id = int(data.split(":", 1)[1])
        except ValueError:
            await tg_answer_callback(client, cb_id, "Ошибка ID")
            return
        with get_db() as conn:
            row = conn.execute(
                "SELECT watched, title FROM watchlist WHERE id = ? AND telegram_id = ?",
                (item_id, tg_id),
            ).fetchone()
            if not row:
                await tg_answer_callback(client, cb_id, "Запись не найдена", show_alert=True)
                return
            new_val = 0 if row["watched"] else 1
            conn.execute(
                "UPDATE watchlist SET watched = ? WHERE id = ? AND telegram_id = ?",
                (new_val, item_id, tg_id),
            )
            conn.commit()
        status_txt = "Отмечено: просмотрено ✅" if new_val else "Возвращено в список ▫️"
        await tg_answer_callback(client, cb_id, status_txt)
        await send_watchlist_menu(client, chat_id, tg_id)
        return

    if data.startswith("wl_del:"):
        try:
            item_id = int(data.split(":", 1)[1])
        except ValueError:
            await tg_answer_callback(client, cb_id, "Ошибка ID")
            return
        with get_db() as conn:
            conn.execute(
                "DELETE FROM watchlist WHERE id = ? AND telegram_id = ?",
                (item_id, tg_id),
            )
            conn.commit()
        await tg_answer_callback(client, cb_id, "Удалено из закладок 🗑")
        await send_watchlist_menu(client, chat_id, tg_id)
        return

    if data.startswith("sim:"):
        parts = data.split(":")
        if len(parts) == 3:
            _, mtype, tid = parts
            await tg_answer_callback(client, cb_id, "Ищу похожие...")
            await send_similar_movies(client, chat_id, tid, mtype)
            return

    if data.startswith("watch:"):
        parts = data.split(":")
        if len(parts) == 3:
            _, mtype, tid = parts
            await tg_answer_callback(client, cb_id, "Перевіряю сервіси...")
            await send_watch_providers(client, chat_id, tid, mtype)
            return

    if data.startswith("dlv:") or data.startswith("dla:"):
        audio_only = data.startswith("dla:")
        url_id = data.split(":", 1)[1].strip()
        target_url = get_pending_url(url_id)
        if not target_url:
            await tg_answer_callback(client, cb_id, "Ссылка устарела. Отправь её ещё раз.", show_alert=True)
            return
        await tg_answer_callback(client, cb_id, "Вытягиваю MP3..." if audio_only else "Скачиваю видео...")
        await tg_send_message(
            client,
            chat_id,
            "🎵 Вытягиваю звук в MP3..." if audio_only else "📥 Скачиваю короткое видео (до 48 МБ)...",
        )
        media_bytes, title, status = await asyncio.to_thread(_download_media_sync, target_url, audio_only)
        # Резерв через TikWM для коротких видео TikTok
        if not media_bytes and not audio_only and "tiktok.com" in target_url.lower():
            tw = await _fetch_tiktok_via_tikwm(client, target_url)
            if tw.get("video_bytes"):
                media_bytes = tw["video_bytes"]
                title = tw.get("title") or "tiktok"
                status = "ok"
        if not media_bytes:
            err_msg = {
                "too_big": "Файл больше 48 МБ — стандартный Telegram Bot API не пропустит его. Используй отдельного бота-загрузчика.",
                "no_ffmpeg": "На сервере не установлен ffmpeg для конвертации в MP3.",
            }.get(status, "Не удалось скачать файл по этой ссылке (возможно, площадка заблокировала запрос).")
            await tg_send_message(client, chat_id, err_msg)
            return

        if audio_only:
            ok = await tg_send_audio_bytes(client, chat_id, media_bytes, "audio.mp3", title=title or "audio")
        else:
            ok = await tg_send_video_bytes(client, chat_id, media_bytes, "video.mp4", caption=title[:200])
        if not ok:
            await tg_send_message(client, chat_id, "Не удалось отправить файл в Telegram (слишком большой или формат не подошёл).")
        return

    await tg_answer_callback(client, cb_id, "Ок")


async def handle_telegram_message(client: httpx.AsyncClient, message: dict) -> None:
    chat = message.get("chat") or {}
    chat_id = chat.get("id")
    if not chat_id:
        return

    sender = message.get("from") or {}
    tg_id = int(sender.get("id", chat_id))
    username = sender.get("username") or ""
    first_name = sender.get("first_name") or "Друг"
    text = (message.get("text") or "").strip()
    caption = (message.get("caption") or "").strip()
    is_anime_hint = any(w in (caption + " " + text).lower() for w in ("/anime", "аниме", "аніме", "anime"))

    upsert_user(tg_id, username, first_name)

    # 1. Фото или скриншот -> Lens + (trace.moe при /anime) + Gemini Vision
    photos = message.get("photo")
    doc = message.get("document") or {}
    is_image_doc = doc.get("mime_type", "").startswith("image/")
    if photos or is_image_doc:
        file_id = photos[-1]["file_id"] if photos else doc.get("file_id")
        if file_id:
            await tg_send_message(client, chat_id, "🔍 Ищу по кадру (обрезка + проверка совпадений)...")
            img_data = await tg_download_file(client, file_id)
            if not img_data:
                await tg_send_message(client, chat_id, "Не удалось скачать изображение из Telegram.")
                return
            result = await run_frame_identification(
                client, [img_data], hint_text=caption, is_anime_hint=is_anime_hint
            )
            await send_identification_results(client, chat_id, result)
            return

    # 2. Короткое видео -> Gemini File API (целиком) + Whisper (звук) + Lens (кадр)
    video = message.get("video") or message.get("video_note")
    if video and video.get("file_id"):
        file_size = video.get("file_size") or 0
        if file_size > 19 * 1024 * 1024:
            await tg_send_message(
                client,
                chat_id,
                "Видео больше 19 МБ — обрежь до короткого отрывка или пришли скриншоты нужных кадров.",
            )
            return
        await tg_send_message(client, chat_id, "🎞 Смотрю ролик целиком и анализирую звук...")
        vid_data = await tg_download_file(client, video["file_id"])
        if not vid_data:
            await tg_send_message(client, chat_id, "Не удалось загрузить видео из Telegram.")
            return
        video_bytes = vid_data[0]
        frames: List[Tuple[bytes, str]] = []
        audio_bytes: Optional[bytes] = None
        if shutil.which("ffmpeg"):
            with tempfile.TemporaryDirectory() as tmpdir:
                vpath = os.path.join(tmpdir, "input.mp4")
                with open(vpath, "wb") as f:
                    f.write(video_bytes)
                frames = await asyncio.to_thread(_extract_frames_with_ffmpeg, vpath, tmpdir, 6)
                if GROQ_API_KEY:
                    audio_bytes = await asyncio.to_thread(_extract_audio_with_ffmpeg, vpath, tmpdir)
        result = await run_frame_identification(
            client,
            images=frames,
            hint_text=caption,
            audio_bytes=audio_bytes,
            video_bytes=video_bytes,
            is_anime_hint=is_anime_hint,
        )
        await send_identification_results(client, chat_id, result)
        uid = save_pending_url(video_url)
        await tg_send_message(
            client,
            chat_id,
            "<i>Нужен сам ролик или звук из него? (до 48 МБ)</i>",
            reply_markup={
                "inline_keyboard": [
                    [
                        {"text": "📥 Скачать видео", "callback_data": f"dlv:{uid}"},
                        {"text": "🎵 Звук MP3", "callback_data": f"dla:{uid}"},
                    ]
                ]
            },
        )
        return

    # 3. /start tv_123456 или 6-значный код для привязки TV/планшета
    pair_code = None
    if text.startswith("/start tv_"):
        pair_code = text.replace("/start tv_", "", 1).strip()
    elif text.isdigit() and len(text) == 6:
        pair_code = text

    if pair_code:
        now = int(time.time())
        with get_db() as conn:
            row = conn.execute(
                "SELECT code, created_at FROM pair_codes WHERE code = ?", (pair_code,)
            ).fetchone()
            if not row or (now - row["created_at"]) > PAIR_TTL_SECONDS:
                await tg_send_message(
                    client,
                    chat_id,
                    f"Код <b>{pair_code}</b> не найден или устарел.\n"
                    "Нажми «Обновить код» в приложении и попробуй ещё раз.",
                )
                return

            conn.execute(
                "UPDATE pair_codes SET telegram_id = ? WHERE code = ?",
                (tg_id, pair_code),
            )
            conn.commit()

        await tg_send_message(
            client,
            chat_id,
            f"Готово, <b>{first_name}</b>! Устройство подключено к «{APP_BRAND}».\n\n"
            "Что умею:\n"
            "• Пришли <b>видео</b>, <b>скриншот</b> или <b>ссылку</b> на TikTok / Reels / YouTube — найду фильм\n"
            "• Для аниме — добавь подпись <code>аниме</code> (подключается <b>trace.moe</b>)\n"
            "• <b>/find описание или цитата</b> — поиск по сюжету\n"
            "• <b>/list</b> — список «Смотреть позже»\n"
            "• <b>/add Название</b> — быстро сохранить фильм",
        )
        return

    if text in ("/start", "/menu"):
        await tg_send_message(
            client,
            chat_id,
            f"Привет, <b>{first_name}</b>! Это бот-компаньон для <b>«{APP_BRAND}»</b>.\n\n"
            "Выбирай кнопку внизу или просто кидай кадр / видео / ссылку:\n"
            "• <b>🎲 Подбор на вечер</b> — фильм по настроению\n"
            "• <b>🔥 Новинки</b> — главные фильмы недели\n"
            "• <b>🎭 Жанры</b> — поиск по жанру\n"
            "• <b>📌 Закладки</b> — список, отметка «просмотрено» и удаление\n"
            "• <b>/find описание</b> — поиск по сюжету или цитате\n"
            "• <b>6-значный код</b> — привязка TV / планшета",
            reply_markup=MAIN_REPLY_KEYBOARD,
        )
        return

    if text in ("/list", "📌 Закладки"):
        await send_watchlist_menu(client, chat_id, tg_id)
        return

    if text in ("/mood", "🎲 Подбор на вечер"):
        await send_mood_menu(client, chat_id)
        return

    if text in ("/trending", "🔥 Новинки"):
        await send_trending(client, chat_id)
        return

    if text in ("/genres", "🎭 Жанры"):
        await send_genres_menu(client, chat_id)
        return

    if text.startswith("/add "):
        movie_title = text[5:].strip()
        if not movie_title:
            await tg_send_message(client, chat_id, "Укажи название: <code>/add Интерстеллар</code>")
            return
        added = add_watchlist_item(tg_id, movie_title)
        if added:
            await tg_send_message(client, chat_id, f"Сохранено в закладки: <b>{movie_title}</b>")
        else:
            await tg_send_message(client, chat_id, f"<b>{movie_title}</b> уже есть в твоих закладках.")
        return

    if text.startswith("/find "):
        query = text[6:].strip()
        if not query:
            await tg_send_message(
                client,
                chat_id,
                "Напиши описание сцены или цитату, например:\n<code>/find парень просыпается на корабле и чинит оранжерейный отсек</code>",
            )
            return
        await tg_send_message(client, chat_id, "🔍 Ищу фильм по описанию...")
        result = await run_frame_identification(client, [], hint_text=query)
        await send_identification_results(client, chat_id, result)
        return

    # 4. Ссылка на TikTok / Instagram / YouTube -> yt-dlp (+видео+аудио+комменты) + fallback OG
    url_match = VIDEO_URL_RE.search(text)
    if url_match:
        video_url = url_match.group(1)
        await tg_send_message(client, chat_id, "🎬 Загружаю ролик, звук и описание...")
        meta = await asyncio.to_thread(_yt_dlp_extract, video_url)
        if "tiktok.com" in video_url.lower() and not (meta.get("video_bytes") or meta.get("frames")):
            tw = await _fetch_tiktok_via_tikwm(client, video_url)
            for k in ("title", "description", "thumbnail_url", "video_bytes", "audio_bytes"):
                if not meta.get(k) and tw.get(k):
                    meta[k] = tw[k]
            if not meta.get("frames") and tw.get("frames"):
                meta["frames"] = tw["frames"]
        if not (meta.get("video_bytes") or meta.get("frames") or meta.get("thumbnail_url")):
            fb = await _fallback_extract_preview(client, video_url)
            for k in ("title", "description", "thumbnail_url"):
                if not meta.get(k) and fb.get(k):
                    meta[k] = fb[k]

        images: List[Tuple[bytes, str]] = list(meta.get("frames") or [])
        thumb_url = meta.get("thumbnail_url") or ""
        if thumb_url and len(images) < 6:
            try:
                th_resp = await client.get(thumb_url, timeout=12.0)
                if th_resp.status_code == 200 and th_resp.content:
                    ctype = th_resp.headers.get("content-type", "image/jpeg").split(";")[0]
                    if ctype.startswith("image/"):
                        images.append((th_resp.content, ctype))
            except Exception as exc:
                print(f"[THUMB ERROR] {exc}")

        hint_parts = []
        if meta.get("title"):
            hint_parts.append(f"Заголовок: {meta['title']}")
        if meta.get("description"):
            hint_parts.append(f"Описание: {meta['description']}")
        if meta.get("comments"):
            hint_parts.append("Комментарии зрителей:\n" + "\n".join(f"- {c}" for c in meta["comments"][:25]))
        extra_note = VIDEO_URL_RE.sub("", text).strip()
        if extra_note:
            hint_parts.append(f"Комментарий пользователя: {extra_note}")
        hint_text = "\n".join(hint_parts)

        if not images and not hint_text and not meta.get("video_bytes"):
            await tg_send_message(
                client,
                chat_id,
                "Не удалось получить кадры с этой ссылки (площадка заблокировала анонимный запрос). "
                "Пришли <b>скриншот</b> кадра или сам <b>видеофайл</b> — сработает надёжнее!",
            )
            return

        result = await run_frame_identification(
            client,
            images=images,
            hint_text=hint_text,
            audio_bytes=meta.get("audio_bytes"),
            video_bytes=meta.get("video_bytes"),
            is_anime_hint=is_anime_hint,
        )
        await send_identification_results(client, chat_id, result)
        return


async def telegram_polling_loop() -> None:
    if not BOT_TOKEN:
        print("[WARN] BOT_TOKEN не задан — Telegram-бот не запущен.")
        return

    offset = 0
    media_groups: Dict[str, List[dict]] = {}
    media_group_tasks: Dict[str, asyncio.Task] = {}

    async def process_media_group(client: httpx.AsyncClient, mg_id: str) -> None:
        await asyncio.sleep(1.5)
        msgs = media_groups.pop(mg_id, [])
        media_group_tasks.pop(mg_id, None)
        if not msgs:
            return
        first = msgs[0]
        chat_id = (first.get("chat") or {}).get("id")
        if not chat_id:
            return
        sender = first.get("from") or {}
        upsert_user(
            int(sender.get("id", chat_id)),
            sender.get("username") or "",
            sender.get("first_name") or "Друг",
        )
        captions = [(m.get("caption") or "").strip() for m in msgs if (m.get("caption") or "").strip()]
        combined_caption = "\n".join(captions)
        is_anime_hint = any(w in combined_caption.lower() for w in ("/anime", "аниме", "аніме", "anime"))

        await tg_send_message(client, chat_id, f"🔍 Анализирую все кадры вместе ({len(msgs)} шт.)...")
        images: List[Tuple[bytes, str]] = []
        for m in msgs[:6]:
            photos = m.get("photo")
            doc = m.get("document") or {}
            file_id = None
            if photos:
                file_id = photos[-1]["file_id"]
            elif doc.get("mime_type", "").startswith("image/"):
                file_id = doc.get("file_id")
            if file_id:
                img_data = await tg_download_file(client, file_id)
                if img_data:
                    images.append(img_data)

        if not images:
            await tg_send_message(client, chat_id, "Не удалось скачать изображения из альбома.")
            return
        result = await run_frame_identification(
            client, images, hint_text=combined_caption, is_anime_hint=is_anime_hint
        )
        await send_identification_results(client, chat_id, result)

    async with httpx.AsyncClient() as client:
        while True:
            try:
                resp = await client.get(
                    f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates",
                    params={
                        "offset": offset,
                        "timeout": 25,
                        "allowed_updates": json.dumps(["message", "callback_query"]),
                    },
                    timeout=35.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    for update in data.get("result", []):
                        offset = update["update_id"] + 1
                        if update.get("callback_query"):
                            await handle_callback_query(client, update["callback_query"])
                        elif update.get("message"):
                            msg = update["message"]
                            mg_id = msg.get("media_group_id")
                            has_image = bool(msg.get("photo")) or (
                                (msg.get("document") or {}).get("mime_type", "").startswith("image/")
                            )
                            if mg_id and has_image:
                                media_groups.setdefault(mg_id, []).append(msg)
                                if mg_id not in media_group_tasks:
                                    media_group_tasks[mg_id] = asyncio.create_task(
                                        process_media_group(client, mg_id)
                                    )
                            else:
                                await handle_telegram_message(client, msg)
                else:
                    await asyncio.sleep(3)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"[TG ERROR] {exc}")
                await asyncio.sleep(3)


# --- FastAPI ---
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    task = asyncio.create_task(telegram_polling_loop())
    yield
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


app = FastAPI(title="KinoBatya Sync & Frame Search API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PairCreateRequest(BaseModel):
    code: Optional[str] = None


class WatchlistAddRequest(BaseModel):
    title: str
    media_type: str = "movie"
    tmdb_id: str = ""


class IdentifyUrlRequest(BaseModel):
    url: str = ""
    hint: str = ""


@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "my-kinohub-api",
        "bot_configured": bool(BOT_TOKEN),
        "frame_search_configured": bool(GEMINI_API_KEY),
        "tmdb_configured": bool(TMDB_API_KEY),
        "google_lens_configured": bool(SERPAPI_API_KEY and PUBLIC_BASE_URL),
        "whisper_configured": bool(GROQ_API_KEY),
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
        "cookies_configured": bool(YTDLP_COOKIES_B64 or YTDLP_COOKIES_TXT),
    }


@app.get("/api/tmp/{token}.jpg")
def serve_temp_image(token: str):
    """Отдаёт временный обрезанный кадр для обратного поиска Google Lens (TTL 5 мин)."""
    _cleanup_temp_images()
    item = TEMP_IMAGES.get(token)
    if not item:
        raise HTTPException(status_code=404, detail="Image expired")
    img_bytes, mime_type, _ = item
    return Response(content=img_bytes, media_type=mime_type)


@app.post("/api/pair/create")
def create_pair_code(payload: PairCreateRequest):
    now = int(time.time())
    code = (payload.code or "").strip()
    if not (code.isdigit() and len(code) == 6):
        code = f"{secrets.randbelow(1000000):06d}"

    with get_db() as conn:
        conn.execute("DELETE FROM pair_codes WHERE created_at < ?", (now - PAIR_TTL_SECONDS,))
        conn.execute(
            "INSERT OR REPLACE INTO pair_codes (code, telegram_id, created_at) VALUES (?, NULL, ?)",
            (code, now),
        )
        conn.commit()
    return {"code": code, "expires_in": PAIR_TTL_SECONDS}


@app.get("/api/pair/status/{code}")
def check_pair_status(code: str):
    if not (code.isdigit() and len(code) == 6):
        raise HTTPException(status_code=400, detail="Invalid code")

    with get_db() as conn:
        row = conn.execute(
            "SELECT telegram_id FROM pair_codes WHERE code = ?", (code,)
        ).fetchone()
        if not row:
            return {"status": "expired"}
        if not row["telegram_id"]:
            return {"status": "pending"}

        user = conn.execute(
            "SELECT telegram_id, username, first_name, token FROM users WHERE telegram_id = ?",
            (row["telegram_id"],),
        ).fetchone()
        if not user:
            return {"status": "pending"}

        return {
            "status": "linked",
            "token": user["token"],
            "user": {
                "telegram_id": user["telegram_id"],
                "username": user["username"],
                "first_name": user["first_name"],
            },
        }


def require_user(authorization: Optional[str]) -> sqlite3.Row:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing token")
    token = authorization.replace("Bearer ", "", 1).strip()
    user = get_user_by_token(token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid token")
    return user


@app.get("/api/watchlist")
def get_watchlist(authorization: Optional[str] = Header(default=None)):
    user = require_user(authorization)
    with get_db() as conn:
        rows = conn.execute(
            "SELECT id, title, media_type, tmdb_id, COALESCE(watched, 0) AS watched, created_at FROM watchlist WHERE telegram_id = ? ORDER BY id DESC",
            (user["telegram_id"],),
        ).fetchall()
    return {"items": [dict(r) for r in rows]}


@app.post("/api/watchlist")
def add_to_watchlist(
    payload: WatchlistAddRequest, authorization: Optional[str] = Header(default=None)
):
    user = require_user(authorization)
    title = payload.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="Title required")
    added = add_watchlist_item(user["telegram_id"], title, payload.media_type, payload.tmdb_id)
    return {"status": "ok" if added else "exists", "title": title}


@app.post("/api/identify/image")
async def identify_image_endpoint(
    file: UploadFile = File(...),
    hint: str = Form(default=""),
):
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(content) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image too large (max 10 MB)")
    mime_type = file.content_type or "image/jpeg"
    async with httpx.AsyncClient() as client:
        result = await run_frame_identification(client, [(content, mime_type)], hint_text=hint)
    if result["error"] == "missing_gemini_key":
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured")
    return result


@app.post("/api/identify/url")
async def identify_url_endpoint(payload: IdentifyUrlRequest):
    url = payload.url.strip()
    hint = payload.hint.strip()
    if not url and not hint:
        raise HTTPException(status_code=400, detail="Provide url or hint")

    images: List[Tuple[bytes, str]] = []
    combined_hint = hint
    audio_bytes: Optional[bytes] = None
    video_bytes: Optional[bytes] = None

    async with httpx.AsyncClient() as client:
        if url:
            meta = await asyncio.to_thread(_yt_dlp_extract, url)
            if "tiktok.com" in url.lower() and not (meta.get("video_bytes") or meta.get("frames")):
                tw = await _fetch_tiktok_via_tikwm(client, url)
                for k in ("title", "description", "thumbnail_url", "video_bytes", "audio_bytes"):
                    if not meta.get(k) and tw.get(k):
                        meta[k] = tw[k]
                if not meta.get("frames") and tw.get("frames"):
                    meta["frames"] = tw["frames"]
            if not (meta.get("video_bytes") or meta.get("frames") or meta.get("thumbnail_url")):
                fb = await _fallback_extract_preview(client, url)
                for k in ("title", "description", "thumbnail_url"):
                    if not meta.get(k) and fb.get(k):
                        meta[k] = fb[k]
            images.extend(meta.get("frames") or [])
            audio_bytes = meta.get("audio_bytes")
            video_bytes = meta.get("video_bytes")
            thumb_url = meta.get("thumbnail_url") or ""
            if thumb_url and len(images) < 6:
                try:
                    th_resp = await client.get(thumb_url, timeout=12.0)
                    if th_resp.status_code == 200 and th_resp.content:
                        ctype = th_resp.headers.get("content-type", "image/jpeg").split(";")[0]
                        if ctype.startswith("image/"):
                            images.append((th_resp.content, ctype))
                except Exception:
                    pass
            parts = []
            if meta.get("title"):
                parts.append(f"Заголовок: {meta['title']}")
            if meta.get("description"):
                parts.append(f"Описание: {meta['description']}")
            if meta.get("comments"):
                parts.append("Комментарии зрителей:\n" + "\n".join(f"- {c}" for c in meta["comments"][:25]))
            if hint:
                parts.append(hint)
            combined_hint = "\n".join(parts)

        result = await run_frame_identification(
            client,
            images=images,
            hint_text=combined_hint,
            audio_bytes=audio_bytes,
            video_bytes=video_bytes,
        )

    if result["error"] == "missing_gemini_key":
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured")
    return result