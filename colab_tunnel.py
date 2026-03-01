#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║           COLAB OLLAMA TUNNEL SERVER  v2.0                          ║
║  Starts Ollama → Cloudflare Tunnel → Registers URL in PostgreSQL    ║
║  Compatible with Office Bifrost Sync Service                        ║
╚══════════════════════════════════════════════════════════════════════╝

USAGE (paste each cell into separate Colab cells):

  CELL 1 — Install deps
    !pip install -q fastapi uvicorn psutil psycopg2-binary requests

  CELL 2 — Config  (edit these)
    OLLAMA_MODEL    = "llama3:8b"
    ACCOUNT_ID      = "gmail-account-1"   # unique per Gmail account
    DATABASE_URL    = "postgresql://..."
    TESTING_PROMPT  = "Reply with just: OK"

  CELL 3 — Run this script
    exec(open("colab_tunnel.py").read())
"""

# ── Standard library ──────────────────────────────────────────────────
import os, re, json, time, signal, logging, subprocess, threading
from datetime import datetime, timezone, timedelta

# ── Third-party ───────────────────────────────────────────────────────
import psutil, requests, psycopg2
from psycopg2.extras import Json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION  ← Edit these before running
# ═══════════════════════════════════════════════════════════════════════
OLLAMA_MODEL   = os.getenv("OLLAMA_MODEL",   "llama3:8b")
ACCOUNT_ID     = os.getenv("ACCOUNT_ID",     "colab-account-1")   # UNIQUE per Gmail
DATABASE_URL   = os.getenv("DATABASE_URL",   "postgresql://avnadmin:PASS@host:port/db?sslmode=require")
TESTING_PROMPT = os.getenv("TESTING_PROMPT", "Reply with just: OK")
OLLAMA_PORT    = int(os.getenv("OLLAMA_PORT", "11434"))
HEALTH_PORT    = int(os.getenv("HEALTH_PORT", "8000"))   # FastAPI health server port
SESSION_TTL_H  = int(os.getenv("SESSION_TTL_H", "3"))    # hours before Colab kills session
HEARTBEAT_SEC  = int(os.getenv("HEARTBEAT_SEC", "60"))   # DB heartbeat interval

# ═══════════════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("colab-tunnel")

# ═══════════════════════════════════════════════════════════════════════
# GLOBALS  (shared between threads)
# ═══════════════════════════════════════════════════════════════════════
TUNNEL_URL: str | None = None
TUNNEL_ID:  int | None = None
CLOUDFLARED_PROC: subprocess.Popen | None = None

# ═══════════════════════════════════════════════════════════════════════
# ① OLLAMA MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════

def kill_existing_ollama() -> None:
    """Kill any Ollama processes left over from previous Colab runs."""
    log.info("Stopping existing Ollama processes…")
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = proc.info["name"] or ""
            cmdline = " ".join(proc.info["cmdline"] or [])
            if "ollama" in name.lower() or "ollama" in cmdline.lower():
                log.info(f"  Killing PID {proc.info['pid']}")
                proc.kill()
                proc.wait(timeout=5)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    time.sleep(2)
    log.info("All Ollama processes stopped.")


def start_ollama() -> None:
    """Start Ollama bound to 0.0.0.0 so the Cloudflare tunnel can reach it."""
    env = os.environ.copy()
    env["OLLAMA_HOST"]    = f"0.0.0.0:{OLLAMA_PORT}"
    env["OLLAMA_ORIGINS"] = "*"

    subprocess.Popen(
        ["ollama", "serve"],
        stdout=open("/tmp/ollama.log", "w"),
        stderr=subprocess.STDOUT,
        env=env,
    )
    log.info(f"Ollama started → 0.0.0.0:{OLLAMA_PORT}")


def wait_for_ollama(timeout: int = 30) -> bool:
    """Poll until Ollama API responds or timeout."""
    log.info("Waiting for Ollama to be ready…")
    for i in range(timeout):
        try:
            r = requests.get(f"http://localhost:{OLLAMA_PORT}/api/tags", timeout=2)
            if r.status_code == 200:
                log.info(f"Ollama ready after {i+1}s")
                return True
        except Exception:
            pass
        time.sleep(1)
    log.error("Ollama did not start within 30s")
    return False


def ensure_model_available() -> None:
    """Pull model if not already downloaded on this Colab session."""
    log.info(f"Checking for model: {OLLAMA_MODEL}")
    try:
        models = requests.get(f"http://localhost:{OLLAMA_PORT}/api/tags").json()
        names  = [m["name"] for m in models.get("models", [])]
        if not any(OLLAMA_MODEL in n for n in names):
            log.info(f"Pulling {OLLAMA_MODEL} — this may take a few minutes…")
            subprocess.run(["ollama", "pull", OLLAMA_MODEL], check=True)
        else:
            log.info(f"Model {OLLAMA_MODEL} already available")
    except Exception as e:
        log.warning(f"Model check failed: {e}")


def verify_binding() -> bool:
    """Confirm Ollama is listening on 0.0.0.0, not 127.0.0.1."""
    result = subprocess.run(["netstat", "-tuln"], capture_output=True, text=True)
    lines  = [l for l in result.stdout.splitlines() if f":{OLLAMA_PORT}" in l and "LISTEN" in l]
    if any("0.0.0.0" in l for l in lines):
        log.info("✅ Ollama bound to 0.0.0.0 (tunnel will work)")
        return True
    log.error("❌ Ollama bound to 127.0.0.1 only — tunnel will NOT work")
    return False


# ═══════════════════════════════════════════════════════════════════════
# ② DATABASE
# ═══════════════════════════════════════════════════════════════════════

def db_connect():
    """Return a new psycopg2 connection (caller must close)."""
    return psycopg2.connect(DATABASE_URL, connect_timeout=10)


def db_init() -> None:
    """Create the ollama_tunnels table if it doesn't exist."""
    sql = """
    CREATE TABLE IF NOT EXISTS ollama_tunnels (
        id          SERIAL PRIMARY KEY,
        account_id  TEXT        NOT NULL UNIQUE,   -- one row per Gmail account
        tunnel_url  TEXT        NOT NULL,
        model       TEXT        NOT NULL DEFAULT 'llama3:8b',
        status      TEXT        NOT NULL DEFAULT 'active',
        created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        expires_at  TIMESTAMPTZ NOT NULL,           -- Colab session TTL
        last_ping   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
        metadata    JSONB
    );
    CREATE INDEX IF NOT EXISTS idx_tunnels_status    ON ollama_tunnels(status);
    CREATE INDEX IF NOT EXISTS idx_tunnels_expires   ON ollama_tunnels(expires_at);
    CREATE INDEX IF NOT EXISTS idx_tunnels_account   ON ollama_tunnels(account_id);
    """
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql)
    log.info("DB table ready: ollama_tunnels")


def db_register(url: str, metadata: dict) -> int:
    """
    Upsert this Colab session into the DB.
    Uses account_id as the conflict key so the same Gmail account
    always overwrites its previous row (new session = new tunnel URL).
    Returns the row ID.
    """
    expires = datetime.now(timezone.utc) + timedelta(hours=SESSION_TTL_H)
    sql = """
    INSERT INTO ollama_tunnels
        (account_id, tunnel_url, model, status, expires_at, metadata)
    VALUES (%s, %s, %s, 'active', %s, %s)
    ON CONFLICT (account_id) DO UPDATE SET
        tunnel_url = EXCLUDED.tunnel_url,
        model      = EXCLUDED.model,
        status     = 'active',
        created_at = NOW(),
        expires_at = EXCLUDED.expires_at,
        last_ping  = NOW(),
        metadata   = EXCLUDED.metadata
    RETURNING id;
    """
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (ACCOUNT_ID, url, OLLAMA_MODEL, expires, Json(metadata)))
            row_id = cur.fetchone()[0]
    log.info(f"Registered in DB → id={row_id} account={ACCOUNT_ID}")
    return row_id


def db_heartbeat(tunnel_id: int) -> None:
    """Update last_ping so the office sync knows this session is still alive."""
    sql = "UPDATE ollama_tunnels SET last_ping = NOW() WHERE id = %s"
    try:
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (tunnel_id,))
    except Exception as e:
        log.warning(f"Heartbeat failed: {e}")


def db_deregister(tunnel_id: int) -> None:
    """Mark this tunnel as stopped when Colab shuts down."""
    sql = "UPDATE ollama_tunnels SET status = 'stopped' WHERE id = %s"
    try:
        with db_connect() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, (tunnel_id,))
        log.info(f"DB: tunnel {tunnel_id} marked as stopped")
    except Exception as e:
        log.warning(f"DB deregister failed: {e}")


# ═══════════════════════════════════════════════════════════════════════
# ③ CLOUDFLARE TUNNEL
# ═══════════════════════════════════════════════════════════════════════

def download_cloudflared() -> None:
    """Download cloudflared binary once per Colab session."""
    if os.path.exists("/tmp/cloudflared"):
        log.info("cloudflared already downloaded")
        return
    log.info("Downloading cloudflared…")
    subprocess.run([
        "wget", "-q",
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",
        "-O", "/tmp/cloudflared"
    ], check=True)
    subprocess.run(["chmod", "+x", "/tmp/cloudflared"], check=True)
    log.info("cloudflared ready")


def start_tunnel() -> str | None:
    """
    Launch cloudflared in the background.
    Parses stdout until it finds the trycloudflare.com URL.
    Returns the URL or None on failure.
    """
    global CLOUDFLARED_PROC

    log.info(f"Starting Cloudflare tunnel → http://localhost:{OLLAMA_PORT}")
    CLOUDFLARED_PROC = subprocess.Popen(
        ["/tmp/cloudflared", "tunnel", "--url", f"http://localhost:{OLLAMA_PORT}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    for _ in range(90):                          # wait up to 90s
        line = CLOUDFLARED_PROC.stdout.readline()
        match = re.search(r"https://[^\s]+\.trycloudflare\.com", line)
        if match:
            url = match.group()
            log.info(f"Tunnel URL: {url}")
            return url
        time.sleep(0.3)

    log.error("Failed to get tunnel URL within 90s")
    return None


# ═══════════════════════════════════════════════════════════════════════
# ④ FASTAPI HEALTH / STATUS SERVER
#    Runs on port 8000 — lets the office monitor this Colab session
# ═══════════════════════════════════════════════════════════════════════

app = FastAPI(
    title="Colab Ollama Tunnel",
    description="Health + status endpoints for the Colab → Bifrost pipeline",
    version="2.0.0",
)

app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health", summary="Liveness check")
async def health():
    """Returns 200 if this Colab session is alive."""
    return {"status": "ok", "account": ACCOUNT_ID, "ts": datetime.now(timezone.utc).isoformat()}


@app.get("/status", summary="Full session status")
async def status():
    """
    Returns tunnel URL, model info, DB ID, and whether Ollama is reachable.
    Used by the office sync service to validate endpoints before registering.
    """
    ollama_ok = False
    models     = []
    try:
        r = requests.get(f"http://localhost:{OLLAMA_PORT}/api/tags", timeout=3)
        if r.status_code == 200:
            ollama_ok = True
            models    = [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass

    return {
        "account_id":  ACCOUNT_ID,
        "tunnel_url":  TUNNEL_URL,
        "tunnel_id":   TUNNEL_ID,
        "model":       OLLAMA_MODEL,
        "ollama_ok":   ollama_ok,
        "models":      models,
        "expires_in":  f"{SESSION_TTL_H}h from start",
        "ts":          datetime.now(timezone.utc).isoformat(),
    }


@app.get("/models", summary="List available models")
async def list_models():
    """Proxy to Ollama /api/tags."""
    try:
        r = requests.get(f"http://localhost:{OLLAMA_PORT}/api/tags", timeout=5)
        return r.json()
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.post("/test", summary="Quick generation test")
async def test_generate():
    """Run a quick generation to confirm the model is working."""
    try:
        start = time.time()
        r = requests.post(
            f"http://localhost:{OLLAMA_PORT}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": TESTING_PROMPT, "stream": False},
            timeout=60,
        )
        return {
            "ok":      r.status_code == 200,
            "elapsed": round(time.time() - start, 2),
            "preview": r.json().get("response", "")[:100] if r.status_code == 200 else None,
        }
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


def run_fastapi():
    """Run FastAPI in a background thread."""
    uvicorn.run(app, host="0.0.0.0", port=HEALTH_PORT, log_level="warning")


# ═══════════════════════════════════════════════════════════════════════
# ⑤ HEARTBEAT THREAD
# ═══════════════════════════════════════════════════════════════════════

def heartbeat_loop():
    """Background thread: ping the DB every HEARTBEAT_SEC seconds."""
    while True:
        time.sleep(HEARTBEAT_SEC)
        if TUNNEL_ID:
            db_heartbeat(TUNNEL_ID)


# ═══════════════════════════════════════════════════════════════════════
# ⑥ GRACEFUL SHUTDOWN
# ═══════════════════════════════════════════════════════════════════════

def shutdown(signum, frame):
    """Mark tunnel as stopped in DB and kill cloudflared on Ctrl+C."""
    log.info("Shutting down…")
    if TUNNEL_ID:
        db_deregister(TUNNEL_ID)
    if CLOUDFLARED_PROC:
        CLOUDFLARED_PROC.terminate()
    raise SystemExit(0)

signal.signal(signal.SIGINT,  shutdown)
signal.signal(signal.SIGTERM, shutdown)


# ═══════════════════════════════════════════════════════════════════════
# ⑦ MAIN
# ═══════════════════════════════════════════════════════════════════════

def main():
    global TUNNEL_URL, TUNNEL_ID

    print("\n" + "═" * 70)
    print("  COLAB OLLAMA TUNNEL SERVER v2.0")
    print("═" * 70)

    # 1. Ollama
    kill_existing_ollama()
    start_ollama()
    if not wait_for_ollama():
        log.error("Aborting — Ollama failed to start")
        return
    if not verify_binding():
        log.error("Aborting — Ollama not on 0.0.0.0")
        return
    ensure_model_available()

    # 2. DB
    db_init()

    # 3. Tunnel
    download_cloudflared()
    TUNNEL_URL = start_tunnel()
    if not TUNNEL_URL:
        log.error("Aborting — tunnel failed")
        return

    # 4. Register in DB
    metadata = {
        "model":      OLLAMA_MODEL,
        "port":       OLLAMA_PORT,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    TUNNEL_ID = db_register(TUNNEL_URL, metadata)

    # 5. Start FastAPI health server (background)
    threading.Thread(target=run_fastapi, daemon=True).start()
    log.info(f"Health server → http://localhost:{HEALTH_PORT}")

    # 6. Start heartbeat thread
    threading.Thread(target=heartbeat_loop, daemon=True).start()

    # 7. Print summary
    print("\n" + "═" * 70)
    print(f"  ✅ TUNNEL ACTIVE")
    print(f"  Tunnel URL : {TUNNEL_URL}")
    print(f"  Model      : {OLLAMA_MODEL}")
    print(f"  Account ID : {ACCOUNT_ID}")
    print(f"  DB row ID  : {TUNNEL_ID}")
    print(f"  Health API : http://localhost:{HEALTH_PORT}/status")
    print("═" * 70 + "\n")

    # 8. Keep alive (monitor tunnel)
    log.info("Monitoring tunnel… (Ctrl+C to stop)")
    check = 0
    while True:
        time.sleep(60)
        check += 1
        try:
            r = requests.get(f"{TUNNEL_URL}/api/tags", timeout=5)
            status = "✅ active" if r.status_code == 200 else "⚠️  degraded"
        except Exception:
            status = "❌ down"
        print(f"[{time.strftime('%H:%M:%S')}] {status}  (uptime: {check}m)")


if __name__ == "__main__":
    main()
