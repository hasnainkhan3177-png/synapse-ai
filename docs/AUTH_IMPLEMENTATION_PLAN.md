# SYNAPSE AI – Authentication & Authorization Readiness Plan

## 1. Current Implementation (`X-Student-Id`)

In [`app.py`](../app.py), active student resolution is implemented by `get_current_student_id()`:

- Reads `X-Student-Id` HTTP header, or falls back to query param `student_id`, form field `student_id`, JSON body `student_id`, and finally `db.DEFAULT_STUDENT_ID` (`"local-student"`).
- Strips non-`[a-zA-Z0-9_-]` characters via regex.
- Never checks a password, cryptographic token, signed cookie, or server-side session.

Cross-student ownership is currently checked logically via `get_current_student_id()` in:
- `GET/POST/DELETE/PUT /subjects*`
- `_assert_explicit_subject_owned()` across `/subjects/<id>/files`, `/subjects/<id>/outline`, `/reset`, `/learning/progress`, `/study-plan/task`, `/flashcards/*`, `/syllabus*`, `/papers*`, `/evaluate/history`
- `db.verify_task_ownership()` and `db.verify_flashcard_ownership()`

## 2. Security Limitations of `X-Student-Id`

1. **Identity Spoofing (Critical):** Any client, browser extension, or `curl` caller can set `X-Student-Id: <target_student>` (or pass `?student_id=...`) and immediately read, modify, or delete that user's subjects, uploaded documents, quizzes, and evaluations.
2. **Default Fallback Exposure:** Requests omitting `X-Student-Id` silently authenticate as `'local-student'`, making the default account readable by any unauthenticated caller if exposed beyond `127.0.0.1`.
3. **No Secret / Password Verification:** The `students` table only stores `(id, name, email, created_at)` with no `password_hash`, `is_active`, `role`, or `last_login_at`.
4. **No CSRF Protection:** State-changing endpoints (`POST`, `PUT`, `PATCH`, `DELETE`) accept cross-origin or simple form/XHR requests without anti-CSRF tokens (`SameSite` cookies + `X-CSRF-Token` validation).
5. **Fallback Resolution on AI Generation Endpoints:** Endpoints using `resolve_subject_id()` when a subject parameter is absent or malformed silently fall back to the caller's first subject instead of failing closed cleanly when an invalid/foreign subject is supplied.
6. **Filesystem Shared Metadata Coupling:** Subject chunk stores (`data/subjects/<subject_id>.json`) and `metadata.json` use slug IDs (`my-subject`, etc.) rather than tenant-prefixed namespaces or opaque UUIDs, creating a shared-file concurrency bottleneck under multi-user traffic.

**Conclusion:** `X-Student-Id` provides **logical namespace separation for single-user / automated local testing only**. It is **not** authentication and is unsafe for multi-user or networked deployments.

---

## 3. Target Secure Authentication Architecture

### A. Database Schema Extensions (`students` & `auth_sessions`)
- Extend `students`:
  - `username TEXT UNIQUE NOT NULL` (or `email TEXT UNIQUE NOT NULL` normalized lowercase)
  - `password_hash TEXT NOT NULL`
  - `role TEXT NOT NULL DEFAULT 'student'`
  - `is_active INTEGER NOT NULL DEFAULT 1`
  - `failed_attempts INTEGER NOT NULL DEFAULT 0`
  - `locked_until TEXT`
- Add `auth_sessions` (if using DB-backed sessions for instant revocation):
  - `id TEXT PRIMARY KEY` (cryptographically random token ID or SHA-256 hash of bearer/cookie secret)
  - `student_id TEXT NOT NULL REFERENCES students(id) ON DELETE CASCADE`
  - `csrf_token TEXT NOT NULL`
  - `created_at TEXT NOT NULL`, `expires_at TEXT NOT NULL`, `revoked_at TEXT`

### B. Registration & Login Flows
- **`POST /auth/register`**:
  - Validate email format, username uniqueness, minimum password policy (>= 10 characters, reject breached/blank passwords).
  - Return uniform validation errors; enforce rate limiting per IP.
  - Create student UUID (`stu_<uuid4>`) + default initial subject inside one DB transaction.
- **`POST /auth/login`**:
  - Look up student by normalized email/username; run constant-time password verification (`check_password_hash`).
  - Increment `failed_attempts` & enforce temporary exponential backoff / lockout on brute-force attempts.
  - On success: rotate session ID (prevent session fixation), issue session cookie (`HttpOnly`, `SameSite=Lax`, `Secure=True` in production HTTPS) and return CSRF token.
- **`POST /auth/logout`**:
  - Mark `auth_sessions.revoked_at = now` and clear cookie (`Max-Age=0`).
- **`GET /auth/me`**:
  - Return authenticated `{id, name, email, role}` or `401 Unauthorized`.

### C. Password Hashing
- Use `argon2-cffi` (Argon2id, OWASP-recommended) or Werkzeug's `generate_password_hash(..., method="scrypt")`.
- Never log plaintext passwords or store reversible encryption.

### D. Session Management & Server-Side Identity
- Configure Flask `SECRET_KEY` from environment (`os.environ["SECRET_KEY"]`), refusing startup in production mode (`FLASK_ENV=production`) if unset or default.
- Implement `@require_auth` decorator resolving identity strictly from server-verified `g.current_student_id` (validated session cookie / revoked check against `auth_sessions`).
- Ignore `X-Student-Id`, query `student_id`, and JSON `student_id` completely in production mode (`401 Unauthorized` when session is missing/expired).
- **Safe Local Development Workflow:** Gate fallback `'local-student'` ONLY behind explicit `SYNAPSE_DEV_AUTH_BYPASS=true` when `FLASK_HOST == "127.0.0.1"` so local single-user dev and existing local-test harnesses continue working deliberately without risking accidental production exposure.

### E. Authorization & Resource Isolation
- Require `@require_auth` on every `/api/*`, `/subjects*`, `/upload*`, `/ask`, `/quiz*`, `/study-plan*`, `/flashcards*`, `/learning/*`, `/syllabus*`, `/papers*`, `/evaluate*`, and `/orchestrator*` route (leaving only `/health`, `/auth/login`, `/auth/register`, and public PWA static shell unauthenticated).
- Enforce `subject_belongs_to_student(subject_id, g.current_student_id)` returning `404 Not Found` (preventing ID enumeration) on every explicit resource parameter (`/ask`, `/quiz`, `/plan`, `/evaluate`, `/orchestrator/run`, `/papers/questions/<id>`, etc.).
- Scope uploaded note chunks and outlines exclusively in database tables (or `data/uploads/<student_id>/<subject_uuid>/`) to remove shared `metadata.json` file-locking races.

### F. CSRF Protection
- Bind an unguessable `csrf_token` (`secrets.token_urlsafe(32)`) to each authenticated session.
- Require `X-CSRF-Token` header on all `POST`, `PUT`, `PATCH`, and `DELETE` API calls from `static/js/api.js` (or `Flask-WTF` `CSRFProtect`), returning `403 Forbidden` on mismatch.
- Configure strict CORS allowlist (same-origin default; never wildcard `*` with `Allow-Credentials: true`).
