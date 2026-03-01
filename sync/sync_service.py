#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════╗
║           BIFROST SYNC SERVICE  v2.0                                ║
║  Polls PostgreSQL → Registers/removes endpoints in Bifrost          ║
║  Runs as a Docker sidecar next to the Bifrost container             ║
╚══════════════════════════════════════════════════════════════════════╝

HOW IT WORKS
─────────────────────────────────────────────────────────────────────
1.  Every SYNC_INTERVAL_SEC seconds it reads ollama_tunnels from PG
2.  Active tunnels  → registered as Ollama provider keys in Bifrost
3.  Expired/stopped → removed from Bifrost and deleted from DB
4.  Exposes a /health endpoint for Docker healthcheck

BIFROST PROVIDER REGISTRATION STRATEGY
─────────────────────────────────────────────────────────────────────
This service writes a fresh config.json into the shared Bifrost data
volume and then does a graceful Docker container restart via the
Docker socket.  This is the most reliable approach for OSS Bifrost
because it does not depend on undocumented internal REST endpoints.

ENV VARS (set in docker-compose.yml)
─────────────────────────────────────────────────────────────────────
DATABASE_URL          PostgreSQL connection string
BIFROST_DATA_DIR      Path to mounted Bifrost data volume  (/bifrost-data)
BIFROST_CONTAINER     Docker container name  (bifrost-gateway)
BIFROST_MODELS        Comma-separated model list  (llama3:8b,qwen2.5:7b)
SYNC_INTERVAL_SEC     How often to sync  (default: 60)
STALE_PING_MINUTES    Mark tunnel dead if no heartbeat for N min (default: 5)
HEALTH_PORT           Port for this service's own health API  (default: 9000)
"""

import os, json, time, logging, subprocess, threading
from datetime import datetime, timezone, timedelta
from pathlib import Path

import psycopg2
import requests
import docker
from fastapi import FastAPI
import uvicorn

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════
DATABASE_URL       = os.environ["DATABASE_URL"]
BIFROST_DATA_DIR   = os.getenv("BIFROST_DATA_DIR",    "/bifrost-data")
BIFROST_CONTAINER  = os.getenv("BIFROST_CONTAINER",   "bifrost-gateway")
BIFROST_MODELS     = os.getenv("BIFROST_MODELS",      "llama3:8b").split(",")
SYNC_INTERVAL_SEC  = int(os.getenv("SYNC_INTERVAL_SEC",  "60"))
STALE_PING_MIN     = int(os.getenv("STALE_PING_MINUTES", "5"))
HEALTH_PORT        = int(os.getenv("HEALTH_PORT",         "9000"))
MAX_RETRIES        = int(os.getenv("MAX_RETRIES",          "3"))
TIMEOUT_MS         = int(os.getenv("TIMEOUT_MS",       "30000"))

# ═══════════════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("bifrost-sync")

# ═══════════════════════════════════════════════════════════════════════
# STATE  (for the health endpoint)
# ═══════════════════════════════════════════════════════════════════════
STATE = {
    "last_sync":       None,
    "active_tunnels":  0,
    "last_restart":    None,
    "sync_count":      0,
    "errors":          [],
}

# ═══════════════════════════════════════════════════════════════════════
# ① DATABASE HELPERS
# ═══════════════════════════════════════════════════════════════════════

def db_connect():
    return psycopg2.connect(DATABASE_URL, connect_timeout=10)


def get_active_tunnels() -> list[dict]:
    """
    Return tunnels that are:
      - status = 'active'
      - expires_at > NOW()
      - last_ping < STALE_PING_MIN minutes ago  (still beating)
    """
    stale_threshold = datetime.now(timezone.utc) - timedelta(minutes=STALE_PING_MIN)
    sql = """
    SELECT id, account_id, tunnel_url, model
    FROM   ollama_tunnels
    WHERE  status     = 'active'
      AND  expires_at > NOW()
      AND  last_ping  > %s
    ORDER  BY created_at;
    """
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (stale_threshold,))
            rows = cur.fetchall()
    return [
        {"id": r[0], "account_id": r[1], "tunnel_url": r[2], "model": r[3]}
        for r in rows
    ]


def get_dead_tunnels() -> list[dict]:
    """
    Return tunnels that are expired OR stale (no heartbeat).
    These should be removed from Bifrost.
    """
    stale_threshold = datetime.now(timezone.utc) - timedelta(minutes=STALE_PING_MIN)
    sql = """
    SELECT id, account_id, tunnel_url
    FROM   ollama_tunnels
    WHERE  status != 'stopped'
      AND  (expires_at <= NOW() OR last_ping <= %s);
    """
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (stale_threshold,))
            rows = cur.fetchall()
    return [{"id": r[0], "account_id": r[1], "tunnel_url": r[2]} for r in rows]


def db_mark_stopped(tunnel_id: int) -> None:
    """Mark a tunnel as stopped after we've removed it from Bifrost."""
    sql = "UPDATE ollama_tunnels SET status = 'stopped' WHERE id = %s"
    with db_connect() as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (tunnel_id,))


# ═══════════════════════════════════════════════════════════════════════
# ② BIFROST CONFIG WRITER
#    Generates config.json and restarts the Bifrost container
# ═══════════════════════════════════════════════════════════════════════

def build_bifrost_config(tunnels: list[dict]) -> dict:
    """
    Generate a Bifrost config.json dict from the list of active tunnels.
    All tunnels appear as separate keys under the 'ollama' provider.
    Bifrost will adaptive-load-balance across all of them automatically.
    """
    keys = []
    for t in tunnels:
        # Use the model from DB if available, else fall back to env default list
        models = [t["model"]] if t.get("model") else BIFROST_MODELS
        keys.append({
            "name":  t["account_id"],     # unique key name = Gmail account ID
            "value": "ollama",            # Ollama doesn't need a real API key
            "models": models,
            "network_config": {
                "base_url":         t["tunnel_url"],
                "max_retries":      MAX_RETRIES,
                "initial_backoff_ms": 500,
                "max_backoff_ms":   5000,
                "timeout_ms":       TIMEOUT_MS,
            },
            "weight": 1.0,
        })

    config = {
        "providers": {
            "ollama": {"keys": keys}
        },
        "config_store": {
            "enabled": True,
            "type":    "sqlite",
            "config":  {"path": "./config.db"},
        },
        "logs_store": {
            "enabled": True,
            "type":    "sqlite",
            "config":  {"path": "./logs.db"},
        },
        # Semantic cache using built-in in-memory store
        "cache": {
            "enabled":     True,
            "type":        "in-memory",
            "ttl_seconds": 3600,
            "max_size":    1000,
        },
    }
    return config


def write_bifrost_config(config: dict) -> Path:
    """Write config.json to the shared Bifrost data volume."""
    path = Path(BIFROST_DATA_DIR) / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(config, f, indent=2)
    log.info(f"Config written → {path} ({len(config['providers']['ollama']['keys'])} keys)")
    return path


def restart_bifrost() -> bool:
    """
    Gracefully restart the Bifrost Docker container so it picks up
    the new config.json.  Uses the Docker socket (mounted in compose).
    """
    try:
        client    = docker.from_env()
        container = client.containers.get(BIFROST_CONTAINER)
        container.restart(timeout=10)
        STATE["last_restart"] = datetime.now(timezone.utc).isoformat()
        log.info(f"Bifrost container '{BIFROST_CONTAINER}' restarted")
        return True
    except docker.errors.NotFound:
        log.error(f"Container '{BIFROST_CONTAINER}' not found")
    except Exception as e:
        log.error(f"Restart failed: {e}")
        STATE["errors"].append(str(e))
    return False


def validate_tunnel(url: str) -> bool:
    """
    Quick sanity check before registering a tunnel.
    Calls /api/tags on the Colab endpoint — if it responds with 200
    and has models, the tunnel is genuinely healthy.
    """
    try:
        r = requests.get(f"{url}/api/tags", timeout=8)
        ok = r.status_code == 200 and len(r.json().get("models", [])) > 0
        if not ok:
            log.warning(f"Validation failed for {url} → {r.status_code}")
        return ok
    except Exception as e:
        log.warning(f"Validation error for {url}: {e}")
        return False


# ═══════════════════════════════════════════════════════════════════════
# ③ MAIN SYNC LOOP
# ═══════════════════════════════════════════════════════════════════════

def sync_once() -> None:
    """
    Full sync cycle:
      1. Garbage-collect dead tunnels from DB
      2. Fetch active tunnels
      3. Validate each tunnel endpoint
      4. Write new Bifrost config.json
      5. Restart Bifrost if config changed
    """
    log.info("─── Sync cycle start ───────────────────────────────────")

    # ── STEP 1: garbage collect dead tunnels ─────────────────────────
    dead = get_dead_tunnels()
    for t in dead:
        log.info(f"🗑️  Dead tunnel → {t['account_id']} ({t['tunnel_url'][:40]}…)")
        db_mark_stopped(t["id"])

    if dead:
        log.info(f"Garbage collected {len(dead)} dead tunnel(s)")

    # ── STEP 2: get active tunnels ────────────────────────────────────
    active = get_active_tunnels()
    log.info(f"Found {len(active)} active tunnel(s) in DB")

    # ── STEP 3: validate each (skip unreachable ones) ─────────────────
    valid = []
    for t in active:
        if validate_tunnel(t["tunnel_url"]):
            valid.append(t)
            log.info(f"  ✅ {t['account_id']} → {t['tunnel_url'][:50]}")
        else:
            log.warning(f"  ❌ {t['account_id']} → unreachable, skipping")
            db_mark_stopped(t["id"])   # treat unreachable as dead

    STATE["active_tunnels"] = len(valid)

    # ── STEP 4: build + write config ──────────────────────────────────
    config     = build_bifrost_config(valid)
    config_str = json.dumps(config, sort_keys=True)
    config_path = Path(BIFROST_DATA_DIR) / "config.json"

    # Only restart if config actually changed
    old_str = ""
    if config_path.exists():
        old_str = config_path.read_text()

    if config_str != old_str:
        write_bifrost_config(config)
        log.info("Config changed → restarting Bifrost…")
        restart_bifrost()
        # Wait for Bifrost to come back up
        time.sleep(5)
    else:
        log.info("Config unchanged — no restart needed")

    # ── Update state ──────────────────────────────────────────────────
    STATE["last_sync"]  = datetime.now(timezone.utc).isoformat()
    STATE["sync_count"] += 1
    log.info(f"─── Sync complete  (active={len(valid)}, total={STATE['sync_count']}) ───")


def sync_loop() -> None:
    """Background thread: run sync_once() every SYNC_INTERVAL_SEC."""
    while True:
        try:
            sync_once()
        except Exception as e:
            log.error(f"Sync error: {e}")
            STATE["errors"].append(str(e))
            if len(STATE["errors"]) > 20:
                STATE["errors"] = STATE["errors"][-20:]
        time.sleep(SYNC_INTERVAL_SEC)


# ═══════════════════════════════════════════════════════════════════════
# ④ FASTAPI HEALTH SERVER  (for Docker healthcheck + monitoring)
# ═══════════════════════════════════════════════════════════════════════

app = FastAPI(title="Bifrost Sync Service", version="2.0.0")


@app.get("/health")
async def health():
    """Liveness check for Docker healthcheck."""
    return {"status": "ok", "ts": datetime.now(timezone.utc).isoformat()}


@app.get("/status")
async def status():
    """Full sync service status — active tunnels, last sync, errors."""
    return STATE


@app.get("/tunnels")
async def tunnels():
    """Live view of all active tunnels from the DB."""
    try:
        return {"tunnels": get_active_tunnels()}
    except Exception as e:
        return {"error": str(e)}


@app.post("/sync")
async def force_sync():
    """Manually trigger a sync cycle (useful for testing)."""
    threading.Thread(target=sync_once, daemon=True).start()
    return {"status": "sync triggered"}


# ═══════════════════════════════════════════════════════════════════════
# ⑤ ENTRYPOINT
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    log.info("Bifrost Sync Service starting…")
    log.info(f"  Sync interval : {SYNC_INTERVAL_SEC}s")
    log.info(f"  Stale timeout : {STALE_PING_MIN}m")
    log.info(f"  Bifrost data  : {BIFROST_DATA_DIR}")
    log.info(f"  Container     : {BIFROST_CONTAINER}")

    # Run first sync immediately
    try:
        sync_once()
    except Exception as e:
        log.error(f"Initial sync failed: {e}")

    # Start background sync loop
    threading.Thread(target=sync_loop, daemon=True).start()

    # Start FastAPI health server (blocking)
    uvicorn.run(app, host="0.0.0.0", port=HEALTH_PORT, log_level="warning")
