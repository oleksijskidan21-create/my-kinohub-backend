import asyncio
import base64
import html
import json
import os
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
from pydantic import BaseModel

# --- Настройки из переменных окружения (Railway / локально) ---
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
TMDB_API_KEY = os.getenv("TMDB_API_KEY", "").strip()
TMDB_LANG = os.getenv("TMDB_LANG", "ru-RU").strip()
DB_PATH = os.getenv("DB_PATH", "kinohub.db")
PAIR_TTL_SECONDS = 600  # 10 минут на сканирование QR-кода

APP_BRAND = "КіноБатя"
VIDEO_URL_RE = re.compile(
    r"(https?://(?:www\.|m\.|vm\.|vt\.)?(?:tiktok\.com|instagram\.com|youtube\.com|youtu\.be)/[^\s]+)",
    re.IGNORECASE,
)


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
        # Очищаем старые записи старше 2 дней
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
    """Возвращает True, если добавлено; False, если уже есть в списке."""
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


# --- Утилиты извлечения кадров (TikTok / Instagram / YouTube / видео) ---
def _extract_frames_with_ffmpeg(video_path: str, out_dir: str, max_frames: int = 3) -> List[Tuple[bytes, str]]:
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


def _yt_dlp_extract(url: str) -> Dict[str, Any]:
    """Синхронная обёртка для yt-dlp (запускается через asyncio.to_thread)."""
    import yt_dlp

    result: Dict[str, Any] = {
        "title": "",
        "description": "",
        "thumbnail_url": "",
        "comments": [],
        "frames": [],
    }
    has_ffmpeg = bool(shutil.which("ffmpeg"))

    with tempfile.TemporaryDirectory() as tmpdir:
        out_tmpl = os.path.join(tmpdir, "clip.%(ext)s")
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
                        result["frames"] = _extract_frames_with_ffmpeg(video_path, tmpdir, max_frames=6)
        except Exception as exc:
            # Если скачивание видео не удалось, пробуем хотя бы метаданные/обложку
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
    """Резервный сбор обложки и подписи (Instagram embed/captioned + OpenGraph для остальных ссылок)."""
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

            # 1) OpenGraph метатеги
            og_img = _extract_meta_tag(page, "og:image")
            og_title = _extract_meta_tag(page, "og:title")
            og_desc = _extract_meta_tag(page, "og:description")

            if og_img and not out["thumbnail_url"]:
                out["thumbnail_url"] = og_img
            if og_title and not out["title"]:
                out["title"] = og_title[:300]
            if og_desc and not out["description"]:
                out["description"] = og_desc[:700]

            # 2) Instagram embed/captioned разметка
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

# --- Распознавание фильма через Gemini Vision + обогащение через TMDB ---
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


async def identify_with_gemini(
    client: httpx.AsyncClient,
    images: List[Tuple[bytes, str]],
    hint_text: str = "",
) -> Dict[str, Any]:
    if not GEMINI_API_KEY:
        return {"error": "missing_gemini_key", "candidates": []}

    prompt = (
        "Ты эксперт по кино и сериалам. Определи фильм, сериал или мультфильм, "
        "анализируя ВСЕ прикреплённые кадры/скриншоты вместе как один ролик, а также текст и комментарии.\n"
        "Правила точности:\n"
        "1. Сначала проверь, есть ли название фильма или сериала прямо в комментариях, субтитрах, "
        "описании или тексте поверх кадра — это самый надёжный источник (учитывай опечатки и сленг).\n"
        "2. Сопоставь ВСЕ кадры одновременно: лица актёров, форму/костюмы, локации, реквизит и текст на экране. "
        "Не делай поспешный вывод по одному тёмному кадру.\n"
        "3. Не подставляй суперпопулярные фильмы (вроде «Оппенгеймера» или «Интерстеллара»), если актёры и детали "
        "сцен реально не совпадают.\n"
        "4. Если на кадре видна дата выхода или упоминание будущего фильма — сохрани точное название и год.\n"
        "5. Оцени confidence честно: high — уверен по прямому совпадению (комментарии/текст/узнаваемый актёр+сцена), "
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
        '      "reason": "Коротко (1 предложение): по каким признакам узнал (актёр, сцена, текст на кадре)"\n'
        "    }\n"
        "  ]\n"
        "}\n"
        "Дай от 1 до 3 самых вероятных вариантов (от самого точного к запасному). "
        "Если определить невозможно, верни {\"candidates\": []}."
    )
    if hint_text.strip():
        prompt += f"\n\nТекстовая подсказка / описание / цитата:\n{hint_text.strip()[:1200]}"

    parts: List[Dict[str, Any]] = [{"text": prompt}]
    for img_bytes, mime_type in images[:6]:
        parts.append(
            {
                "inline_data": {
                    "mime_type": mime_type or "image/jpeg",
                    "data": base64.b64encode(img_bytes).decode("ascii"),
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

    resp = await client.post(url, json=payload, timeout=45.0)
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


async def run_frame_identification(
    client: httpx.AsyncClient,
    images: List[Tuple[bytes, str]],
    hint_text: str = "",
) -> Dict[str, Any]:
    res = await identify_with_gemini(client, images, hint_text)
    if res["error"]:
        return res

    enriched = []
    for cand in res["candidates"]:
        enriched.append(await enrich_with_tmdb(client, cand))
    return {"error": None, "candidates": enriched}


# --- Telegram Bot (long-polling, не требует webhook) ---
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
        timeout=30.0,
    )
    if dl.status_code != 200:
        return None

    ext = os.path.splitext(file_path)[1].lower()
    mime = "image/jpeg"
    if ext == ".png":
        mime = "image/png"
    elif ext == ".webp":
        mime = "image/webp"
    return dl.content, mime


def _format_candidate_caption(item: Dict[str, Any], index: int = 1) -> str:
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
            "Поиск по кадрам ещё не активирован: добавь переменную <code>GEMINI_API_KEY</code> "
            "в настройках Railway (бесплатный ключ можно получить в Google AI Studio).",
        )
        return
    if err:
        await tg_send_message(
            client,
            chat_id,
            "Не удалось распознать кадр из-за временной ошибки сервиса. Попробуй ещё раз чуть позже.",
        )
        return

    candidates = result.get("candidates") or []
    if not candidates:
        await tg_send_message(
            client,
            chat_id,
            "Не смог уверенно определить фильм по этому кадру. "
            "Попробуй другой кадр (крупнее лицо актёра или момент с субтитрами) либо допиши подсказку.",
        )
        return

    # Лучший вариант отправляем с постером (если есть TMDB), остальные — компактно ниже
    best = candidates[0]
    best_save_id = save_pending_item(
        best.get("title", ""), best.get("media_type", "movie"), best.get("tmdb_id", "")
    )
    keyboard = [[{"text": "➕ В закладки", "callback_data": f"save:{best_save_id}"}]]
    if best.get("tmdb_id"):
        media_slug = "tv" if best.get("media_type") == "tv" else "movie"
        keyboard[0].append(
            {
                "text": "🎬 TMDB",
                "url": f"https://www.themoviedb.org/{media_slug}/{best['tmdb_id']}",
            }
        )
    reply_markup = {"inline_keyboard": keyboard}

    caption = _format_candidate_caption(best, index=1)
    sent_photo = False
    if best.get("poster_url"):
        sent_photo = await tg_send_photo(
            client, chat_id, best["poster_url"], caption, reply_markup=reply_markup
        )
    if not sent_photo:
        await tg_send_message(client, chat_id, caption, reply_markup=reply_markup)

    # Дополнительные варианты (если есть)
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
                "\n<i>💡 Не уверен на 100%. Если это не тот фильм — пришли 2–3 скриншота альбомом "
                "(вместе со скрином комментариев), так точность намного выше!</i>"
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
            "<i>💡 Не уверен на 100%. Пришли 2–3 скриншота альбомом (лучше вместе со скрином комментариев) — определю точнее!</i>",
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

    upsert_user(tg_id, username, first_name)

    # 1. Фото или скриншот -> поиск фильма по кадру
    photos = message.get("photo")
    doc = message.get("document") or {}
    is_image_doc = doc.get("mime_type", "").startswith("image/")
    if photos or is_image_doc:
        file_id = photos[-1]["file_id"] if photos else doc.get("file_id")
        if file_id:
            await tg_send_message(client, chat_id, "🔍 Анализирую кадр...")
            img_data = await tg_download_file(client, file_id)
            if not img_data:
                await tg_send_message(client, chat_id, "Не удалось скачать изображение из Telegram.")
                return
            result = await run_frame_identification(client, [img_data], hint_text=caption)
            await send_identification_results(client, chat_id, result)
            return

    # 2. Короткое видео, присланное прямо в бот -> вытаскиваем кадры через ffmpeg
    video = message.get("video") or message.get("video_note")
    if video and video.get("file_id"):
        if not shutil.which("ffmpeg"):
            await tg_send_message(
                client,
                chat_id,
                "Для разбора присланных видеофайлов на сервере нужен <code>ffmpeg</code>. "
                "Пока можешь прислать <b>скриншот</b> кадра или <b>ссылку</b> на TikTok / Reels / YouTube!",
            )
            return
        file_size = video.get("file_size") or 0
        if file_size > 19 * 1024 * 1024:
            await tg_send_message(
                client,
                chat_id,
                "Видео больше 19 МБ — пришли скриншот нужного кадра или ссылку на ролик.",
            )
            return
        await tg_send_message(client, chat_id, "🎞 Вытаскиваю кадры из видео и ищу фильм...")
        vid_data = await tg_download_file(client, video["file_id"])
        if not vid_data:
            await tg_send_message(client, chat_id, "Не удалось загрузить видео.")
            return
        with tempfile.TemporaryDirectory() as tmpdir:
            vpath = os.path.join(tmpdir, "input.mp4")
            with open(vpath, "wb") as f:
                f.write(vid_data[0])
            frames = await asyncio.to_thread(_extract_frames_with_ffmpeg, vpath, tmpdir, 6)
        if not frames:
            await tg_send_message(client, chat_id, "Не удалось извлечь кадры из этого видео.")
            return
        result = await run_frame_identification(client, frames, hint_text=caption)
        await send_identification_results(client, chat_id, result)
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
            "• Пришли <b>скриншот</b> или <b>ссылку</b> на TikTok / Reels / YouTube — найду фильм\n"
            "• <b>/find описание или цитата</b> — поиск по сюжету\n"
            "• <b>/list</b> — твой список «Смотреть позже»\n"
            "• <b>/add Название</b> — быстро сохранить фильм",
        )
        return

    if text == "/start":
        await tg_send_message(
            client,
            chat_id,
            f"Привет, <b>{first_name}</b>! Это бот-компаньон для <b>«{APP_BRAND}»</b>.\n\n"
            "🔍 <b>Поиск по кадрам:</b> просто отправь скриншот из фильма или ссылку на "
            "TikTok, Instagram Reels или YouTube Shorts.\n"
            "📝 <b>/find описание</b> — найти фильм по сюжету или цитате\n"
            "📌 <b>/list</b> — список «Смотреть позже»\n"
            "➕ <b>/add Название</b> — добавить фильм вручную\n"
            "📺 <b>6-значный код</b> — привязать приложение на TV или планшете",
        )
        return

    if text == "/list":
        with get_db() as conn:
            rows = conn.execute(
                "SELECT title FROM watchlist WHERE telegram_id = ? ORDER BY id DESC LIMIT 30",
                (tg_id,),
            ).fetchall()
        if not rows:
            await tg_send_message(
                client,
                chat_id,
                "Список «Смотреть позже» пока пуст.\n"
                "Отправь кадр из фильма или добавь вручную: <code>/add Дюна</code>",
            )
            return
        lines = [f"{i + 1}. {r['title']}" for i, r in enumerate(rows)]
        await tg_send_message(
            client, chat_id, "<b>Твой список «Смотреть позже»:</b>\n" + "\n".join(lines)
        )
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

    # 4. Ссылка на TikTok / Instagram / YouTube -> yt-dlp + кадры + Gemini
    url_match = VIDEO_URL_RE.search(text)
    if url_match:
        video_url = url_match.group(1)
        await tg_send_message(client, chat_id, "🎬 Загружаю кадры и описание ролика...")
        meta = await asyncio.to_thread(_yt_dlp_extract, video_url)
        if not (meta.get("frames") or meta.get("thumbnail_url") or meta.get("description")):
            fb = await _fallback_extract_preview(client, video_url)
            for k in ("title", "description", "thumbnail_url"):
                if not meta.get(k) and fb.get(k):
                    meta[k] = fb[k]

        images: List[Tuple[bytes, str]] = list(meta.get("frames") or [])
        thumb_url = meta.get("thumbnail_url") or ""
        if thumb_url and len(images) < 4:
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
        # Если пользователь добавил комментарий рядом со ссылкой
        extra_note = VIDEO_URL_RE.sub("", text).strip()
        if extra_note:
            hint_parts.append(f"Комментарий пользователя: {extra_note}")
        hint_text = "\n".join(hint_parts)

        if not images and not hint_text:
            await tg_send_message(
                client,
                chat_id,
                "Не удалось получить кадры или описание с этой ссылки "
                "(возможно, пост закрытый или площадка заблокировала запрос). "
                "Сделай обычный <b>скриншот</b> кадра и пришли его сюда — сработает надёжнее!",
            )
            return

        result = await run_frame_identification(client, images, hint_text=hint_text)
        await send_identification_results(client, chat_id, result)
        return


async def telegram_polling_loop() -> None:
    if not BOT_TOKEN:
        print("[WARN] BOT_TOKEN не задан — Telegram-бот не запущено.")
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
        result = await run_frame_identification(client, images, hint_text=combined_caption)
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
        "ffmpeg_available": bool(shutil.which("ffmpeg")),
    }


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
            "SELECT id, title, media_type, tmdb_id, created_at FROM watchlist WHERE telegram_id = ? ORDER BY id DESC",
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
    """Загрузка кадра/скриншота с сайта или приложения."""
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
    """Поиск фильма по ссылке на TikTok / Instagram Reels / YouTube Shorts или описанию."""
    url = payload.url.strip()
    hint = payload.hint.strip()
    if not url and not hint:
        raise HTTPException(status_code=400, detail="Provide url or hint")

    images: List[Tuple[bytes, str]] = []
    combined_hint = hint

    async with httpx.AsyncClient() as client:
        if url:
            meta = await asyncio.to_thread(_yt_dlp_extract, url)
            if not (meta.get("frames") or meta.get("thumbnail_url") or meta.get("description")):
                fb = await _fallback_extract_preview(client, url)
                for k in ("title", "description", "thumbnail_url"):
                    if not meta.get(k) and fb.get(k):
                        meta[k] = fb[k]
            images.extend(meta.get("frames") or [])
            thumb_url = meta.get("thumbnail_url") or ""
            if thumb_url and len(images) < 4:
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

        result = await run_frame_identification(client, images, hint_text=combined_hint)

    if result["error"] == "missing_gemini_key":
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY is not configured")
    return result