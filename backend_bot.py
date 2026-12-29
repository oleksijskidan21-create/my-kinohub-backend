import asyncio
import os
import secrets
import sqlite3
import time
from contextlib import asynccontextmanager
from typing import Optional

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# --- Налаштування з env (Render / Railway / локально) ---
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
DB_PATH = os.getenv("DB_PATH", "kinohub.db")
PAIR_TTL_SECONDS = 600  # 10 хвилин на сканування QR-коду


# --- База даних SQLite ---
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


# --- Telegram Bot (long-polling, не потребує webhook) ---
async def tg_send_message(client: httpx.AsyncClient, chat_id: int, text: str) -> None:
    if not BOT_TOKEN:
        return
    await client.post(
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
        json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
        timeout=15.0,
    )


async def handle_telegram_message(client: httpx.AsyncClient, message: dict) -> None:
    chat = message.get("chat") or {}
    chat_id = chat.get("id")
    if not chat_id:
        return

    sender = message.get("from") or {}
    tg_id = int(sender.get("id", chat_id))
    username = sender.get("username") or ""
    first_name = sender.get("first_name") or "Друже"
    text = (message.get("text") or "").strip()

    upsert_user(tg_id, username, first_name)

    # /start tv_123456 або просто 6-значний код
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
                    "Код <b>" + pair_code + "</b> не знайдено або він протермінований.\n"
                    "Натисни «Оновити код» у додатку на TV/телефоні й спробуй ще раз.",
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
            f"Готово, <b>{first_name}</b>! Пристрій успішно підключено до твого акаунта «Мій Кінохаб».\n\n"
            "Команди бота:\n"
            "• <b>/list</b> — показати список «Дивитися пізніше»\n"
            "• <b>/add Назва фільму</b> — додати фільм у список",
        )
        return

    if text == "/start":
        await tg_send_message(
            client,
            chat_id,
            f"Привіт, <b>{first_name}</b>! Це бот-компанйон для додатка <b>«Мій Кінохаб»</b>.\n\n"
            "• Відскануй QR-код у додатку (або надішли 6-значний код сюди), щоб увійти на TV чи планшеті.\n"
            "• <b>/list</b> — твій список «Дивитися пізніше»\n"
            "• <b>/add Назва фільму</b> — швидко зберегти фільм",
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
                "Список «Дивитися пізніше» поки порожній.\nДодай перший фільм: <code>/add Дюна</code>",
            )
            return
        lines = [f"{i + 1}. {r['title']}" for i, r in enumerate(rows)]
        await tg_send_message(
            client, chat_id, "<b>Твій список «Дивитися пізніше»:</b>\n" + "\n".join(lines)
        )
        return

    if text.startswith("/add "):
        movie_title = text[5:].strip()
        if not movie_title:
            await tg_send_message(client, chat_id, "Вкажи назву, наприклад: <code>/add Інтерстеллар</code>")
            return
        with get_db() as conn:
            conn.execute(
                "INSERT INTO watchlist (telegram_id, title, created_at) VALUES (?, ?, ?)",
                (tg_id, movie_title, int(time.time())),
            )
            conn.commit()
        await tg_send_message(client, chat_id, f"Збережено у «Дивитися пізніше»: <b>{movie_title}</b>")
        return


async def telegram_polling_loop() -> None:
    if not BOT_TOKEN:
        print("[WARN] BOT_TOKEN не задано — Telegram-бот не запущено.")
        return

    offset = 0
    async with httpx.AsyncClient() as client:
        while True:
            try:
                resp = await client.get(
                    f"https://api.telegram.org/bot{BOT_TOKEN}/getUpdates",
                    params={"offset": offset, "timeout": 25},
                    timeout=35.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    for update in data.get("result", []):
                        offset = update["update_id"] + 1
                        msg = update.get("message")
                        if msg:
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


app = FastAPI(title="MyKinoHub Sync API", lifespan=lifespan)

# Дозволяємо запити з WebView / Lampa / GitHub Pages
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


@app.get("/")
def health():
    return {"status": "ok", "service": "my-kinohub-api", "bot_configured": bool(BOT_TOKEN)}


@app.post("/api/pair/create")
def create_pair_code(payload: PairCreateRequest):
    now = int(time.time())
    code = (payload.code or "").strip()
    if not (code.isdigit() and len(code) == 6):
        code = f"{secrets.randbelow(1000000):06d}"

    with get_db() as conn:
        # Чистимо старі протерміновані коди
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
    with get_db() as conn:
        conn.execute(
            "INSERT INTO watchlist (telegram_id, title, media_type, tmdb_id, created_at) VALUES (?, ?, ?, ?, ?)",
            (user["telegram_id"], title, payload.media_type, payload.tmdb_id, int(time.time())),
        )
        conn.commit()
    return {"status": "ok", "title": title}
