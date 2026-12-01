# Personal Chef Assistant

FastAPI cooking assistant with browser-private chat threads, SQLite-backed message history, and a saved ingredient list for each thread.

## Run locally

Install the packages in `requirements.txt`, set `OPENAI_API_KEY` (used by the existing Gemini client configuration) and optionally `YOUTUBE_API_KEY`, then start the app with Uvicorn. The default database is `data/chat_sessions.sqlite3`; override it with `CHAT_DB_PATH`.

For local HTTP development, `COOKIE_SECURE` defaults to `false`. Set `COOKIE_SECURE=true` when serving the app over HTTPS. The `owner_token` cookie is HttpOnly and SameSite=Lax. Sessions are isolated to the browser holding that cookie; there is no account recovery, and clearing browser cookies loses access to its threads.

## Persistent container data

The Docker image stores the SQLite database under `/data/chat_sessions.sqlite3`. Mount a persistent volume at `/data` in production (for example, a named Docker volume or the platform's persistent disk). Do not rely on the container's writable layer for durable history. Use HTTPS and set `COOKIE_SECURE=true` in production.

## API overview

- `POST /api/sessions` — create a chat thread.
- `GET /api/sessions` — list threads for the current browser owner.
- `GET /api/sessions/{id}/messages` — load ordered chat history for an owned thread.
- `GET` / `PUT /api/sessions/{id}/inventory` — read or replace that thread's saved ingredients.
- `POST /api/sessions/{id}/ask` — send a cooking question and persist the completed turn.
- `POST /api/sessions/{id}/ingest` — ingest YouTube, web, or blog references into that thread's cooking index.

A session ID is not a credential: every endpoint checks the HttpOnly owner cookie and returns 404 for sessions not owned by that browser.
