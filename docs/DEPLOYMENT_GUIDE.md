# SYNAPSE AI — Production Deployment, Backup & Security Guide

## 1. Current Architecture & Cost Breakdown

SYNAPSE AI currently executes against **SQLite** + **subject JSON chunk stores** inside `SYNAPSE_DATA_DIR` (`./data` locally, `/var/data/synapse` on Render Persistent Disk).

- **Free of Charge (Local / Dev / Demo):**
  - Groq API free tier (`GROQ_API_KEY`)
  - Local SQLite + local disk (`127.0.0.1:5000`)
  - **Oracle Cloud Always Free VM** (Ampere A1 ARM up to 4 OCPUs / 24 GB RAM, or AMD E2.1.Micro 1 GB RAM + 200 GB Block Storage free tier) — persistent storage via `SYNAPSE_DATA_DIR=/var/data/synapse`!
  - Render **Free Web Service** (ephemeral filesystem — data resets on redeploy/sleep; suitable ONLY for temporary public demos, NOT persistent user data!)
- **Paid Infrastructure Required for Managed PaaS Disk or Multi-Instance Scale:**
  - **Render Starter Web Service + Persistent Disk** (~USD \$7/mo web service + ~\$0.25/GB/mo disk) — mounts `/var/data/synapse` via `SYNAPSE_DATA_DIR` so SQLite + uploaded note stores survive deploys/restarts across Gunicorn workers (`--workers 1` or `--workers 2` with SQLite WAL).
  - **Managed PostgreSQL + S3/R2 Private Object Storage** — required for horizontal multi-instance scaling (see `docs/postgres_schema.sql` & `scripts/migrate_sqlite_to_postgres.py`; `db.py` reports `postgres_ready: false` until the live Postgres adapter is wired and tested).

---

## 2. Production Start Command & Hosting Files

- **`Procfile`**: `web: gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 2 --threads 4 --timeout 120 app:app`
- **`Dockerfile` / `.dockerignore`**: Python 3.12 slim + `tesseract-ocr` + non-root user + `/var/data/synapse` volume mount.
- **`render.yaml`**: Configures `FLASK_ENV=production`, `SYNAPSE_REQUIRE_AUTH=true`, `SYNAPSE_ALLOW_HEADER_AUTH=false`, auto-generated `SECRET_KEY`, `/var/data/synapse` disk, and `/health` probe.
- **System Packages (Linux / Oracle Cloud Ubuntu)**: Install `tesseract-ocr` and `tesseract-ocr-eng` if OCR on scanned PDFs is required (`sudo apt-get install -y tesseract-ocr tesseract-ocr-eng`).

---

## 2B. Oracle Cloud Always Free Deployment Notes

1. **VM Shape Choice**: Prefer **Ampere A1 (`VM.Standard.A1.Flex`)** (2–4 OCPUs, 6–24 GB RAM) over `VM.Standard.E2.1.Micro` (1 GB RAM), because `scikit-learn` + `pymupdf` + `tesseract` + 2 Gunicorn workers can exhaust 1 GB RAM without swap.
2. **HTTPS Requirement (`SESSION_COOKIE_SECURE`)**: When `FLASK_ENV=production`, Flask sets `Secure` on session cookies. **Serving over plain `http://<PUBLIC_IP>:5000` without TLS will cause browsers to drop session cookies!** Place **Nginx + Certbot (Let's Encrypt)** or **Caddy** (with a domain / DuckDNS / Nip.io HTTPS) in front of Gunicorn (`127.0.0.1:5000`), and open ports `80` and `443` in both Oracle VCN Security List and VM `iptables`/`ufw`.
3. **Persistent Storage (`SYNAPSE_DATA_DIR`)**: Point `SYNAPSE_DATA_DIR=/var/data/synapse` to a persistent directory on your Oracle VM boot/block volume (outside the repo checkout or Docker container) and run `chown` to the service user.

---

## 3. Environment Variables Checklist

Required in production:
- `FLASK_ENV=production`
- `SECRET_KEY=<at least 32 random chars>` (app refuses to start in production if missing or placeholder)
- `GROQ_API_KEY=<valid Groq key>`
- `SYNAPSE_REQUIRE_AUTH=true`
- `SYNAPSE_ALLOW_HEADER_AUTH=false`
- `SYNAPSE_DATA_DIR=/var/data/synapse` (on Render Persistent Disk)
- `SESSION_TTL_HOURS=168`

---

## 4. Security Checklist

- [x] Real registration & login (`POST /auth/register`, `POST /auth/login`) with `scrypt` password hashing
- [x] Server-side hashed session tokens (`auth_sessions`) with HttpOnly + SameSite=Lax + Secure cookies (HTTPS)
- [x] CSRF token verification (`X-CSRF-Token`) on all mutating endpoints
- [x] Brute-force account lockout (5 failures -> 15-min cooldown) + sliding-window IP rate limit
- [x] `X-Student-Id` spoofing and `'local-student'` default fallback blocked in production (`401 Unauthorized`)
- [x] Strict resource ownership validation (`_assert_explicit_subject_owned`, `verify_task_ownership`, `verify_plan_ownership`, `verify_flashcard_ownership`, `delete_subject_records`)
- [x] SSRF validation on outbound web requests (`web_search.py`)
- [x] Security headers (`CSP`, `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `HSTS`) and `no-store` cache control on private API responses

---

## 5. Backup, Recovery & Rollback

### Backup (`SYNAPSE_DATA_DIR`)
Run online SQLite hot backup (`sqlite3 .backup` or Python `sqlite3.Connection.backup()`) and archive `SYNAPSE_DATA_DIR/subjects/` before every upgrade:
```bash
python -c "import sqlite3; s=sqlite3.connect('/var/data/synapse/synapse.db'); d=sqlite3.connect('/var/data/synapse/backup.db'); s.backup(d); d.close(); s.close()"
```

### PostgreSQL Migration Pre-Flight (Dry Run)
```bash
python scripts/migrate_sqlite_to_postgres.py --sqlite data/synapse.db --dry-run
```

### Rollback Procedure
1. Stop Gunicorn / Render deploy or redeploy the previous release commit.
2. Restore the pre-deploy `backup.db` -> `synapse.db` and pre-deploy `subjects/*.json` snapshot cleanly.
3. Verify `GET /health` returns `{"status": "ok", "db_ok": true}`.
