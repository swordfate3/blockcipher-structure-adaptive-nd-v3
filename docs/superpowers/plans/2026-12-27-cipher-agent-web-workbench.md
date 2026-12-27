# Cipher Agent Web Workbench Implementation Plan

> **For agentic workers:** Follow `subagent-driven-development` with strictly serial writing subagents (per global `AGENTS.md`). Subagents must never run `git commit/push`, never modify `cipher-lab/`, and never launch real long GPU training.

**Goal:** Build a single-command local interactive web workbench (`python -B -m cipher_agent web`) consisting of a FastAPI + SSE backend (`src/cipher_agent/web/`) and a React + TypeScript + Vite + Recharts SPA (`frontend/`) that manages new analysis jobs, streams live LangGraph events, handles dual human-in-the-loop approval interrupts, and renders interactive read-only Innovation 1/2 accuracy charts and reports.

**Architecture:** `cipher_agent.web` exposes `/api/v1/*` JSON + SSE endpoints over the existing immutable `RunStore`, SQLite checkpoints, and subprocess-isolated CLI (`analyze` / `resume`), enforcing single-active-job concurrency, strict `127.0.0.1` default binding, path-traversal protection, and zero secret exposure. `cipher-agent/frontend/` compiles a self-contained offline SPA bundle into `src/cipher_agent/web/static/` served directly by FastAPI.

**Tech Stack:** FastAPI, Uvicorn, python-multipart, Pydantic v2, React 19, TypeScript 5, Vite 6, Recharts, lucide-react, pytest, ruff, mypy --strict.

**Spec:** `docs/superpowers/specs/2026-12-27-cipher-agent-web-workbench-design.md`

---

## Global Constraints

1. All changes live inside `.worktrees/innovation3-agent/cipher-agent/` and `docs/superpowers/`; zero modifications to `cipher-lab/` or root `.venv`.
2. `python -B -m cipher_agent check` must remain lightweight with zero `torch` AND zero `fastapi`/`uvicorn` imports and zero file writes.
3. Default bind host is `127.0.0.1`; API keys (`CIPHER_AGENT_API_KEY` or Pi `~/.pi/agent/models.json` `providers.subopenai` key when `use_pi_ds_flash=true`) stay strictly in backend process/subprocess memory and are redacted from any error response, log, SSE event, or frontend bundle.
4. Read-only result endpoints (`/api/v1/runs`, `/api/v1/runs/{run_id}`, `/artifacts/*`) never invoke encryption, training, model forward, or SQLite DDL/WAL setup; SQLite checkpoints are inspected only when present via read-only URI `file:...?mode=ro` with graceful fallback on lock contention, and `manifest_valid` is cached by manifest `(mtime_ns, size)`.
5. `run_id` strictly validated against `[A-Za-z0-9][A-Za-z0-9_-]{0,63}`; duplicate `run_id` returns `409 Conflict`; uploaded files are basename-sanitized, suffix-checked, and staged outside `runs_root` (`runs_root.parent / ".web_staging"`) before spawning `analyze` via `sys.executable` with explicit `PYTHONPATH` so `RunStore.claim` never collides; artifact download strictly verified inside `run_dir.resolve()` with allowlisted extensions; single active job lock (memory + `runs_root / ".active_job.json"` PID liveness check + lifespan cleanup) returning HTTP `409 Conflict` when busy.
6. `POST /api/v1/check` accepts only multipart upload + preset/budget JSON (never client filesystem paths), creates zero files in `runs_root`, and cleans temporary files.
7. Python backend must pass `ruff check .`, `mypy --strict`, and `pytest`; frontend must pass `npm run typecheck` and `npm run build` with zero errors.

## Review Focus

1. **Path traversal or arbitrary file download via `/api/v1/runs/{run_id}/artifacts/{rel_path}`**: Requests containing `..`, symlinks pointing outside `run_dir`, or disallowed extensions (e.g. `.sqlite`, `.pt`, `.env`) must return HTTP `400`/`403`/`404`. (Tested in Task W1)
2. **API key or runtime secret exposure through `/api/v1/health`, `/api/v1/runs`, SSE streams, or error responses**: Responses must expose only `llm_configured: bool`, never `apiKey`/`CIPHER_AGENT_API_KEY`, even when subprocess stderr fails; Public KAT in `verified_cipher.json` is explicitly exempted as public cipher spec data. (Tested in Task W1)
3. **Upload staging vs `RunStore.claim` & concurrent GPU job collision**: Uploading via `POST /api/v1/runs` must stage files outside `runs_root` so a real short-lived subprocess `analyze` claim succeeds without `RunAlreadyExistsError`; submitting a second job while active returns `409 Conflict`, and lock releases cleanly after exit or stale PID detection. (Tested in Task W1)
4. **Read-only SQLite checkpoint inspection & CLI `check` import hygiene**: `GET /api/v1/runs/{id}` must never create `checkpoints.sqlite` when absent and must degrade gracefully on SQLite lock; adding `web` to `cli.py` must not pull `fastapi`, `uvicorn`, or `torch` into `sys.modules` during `cipher_agent check`. (Tested in Task W1)
5. **Frontend resilience with partial/failed/interrupted runs & cross-run comparison**: Runs with only `verified_cipher.json`, pending interrupt gates, multiple `attempts/`, or `innovation2_result.arms == []` (both real `live-dsflash-uknit-5080-01` and `live-dsflash-speck64-02`) must render cleanly without runtime crashes or NaN chart failures, alongside a cross-run comparison view. (Verified in Task W2 & W4)

---

### Task W1: FastAPI Web Backend, SSE Stream, Subprocess Manager & CLI `web` Subcommand

**Files:**
- Create: `cipher-agent/src/cipher_agent/web/__init__.py`
- Create: `cipher-agent/src/cipher_agent/web/schemas.py`
- Create: `cipher-agent/src/cipher_agent/web/reader.py`
- Create: `cipher-agent/src/cipher_agent/web/manager.py`
- Create: `cipher-agent/src/cipher_agent/web/app.py`
- Modify: `cipher-agent/src/cipher_agent/cli.py` (add lazy `web` subcommand only)
- Test: `cipher-agent/tests/unit/test_web_api_unit.py`

**Interfaces:**
- Consumes: `cipher_agent.schemas.*`, `cipher_agent.storage.run_store.RunStore`, `cipher_agent.reporting.report.render_report`, `cipher_agent.reporting.charts.load_artifact` (NO `open_sqlite_checkpointer` in read-only GET handlers!).
- Produces:
  - `cipher_agent.web.app.create_app(runs_root: Path, *, configs_dir: Path | None = None, static_dir: Path | None = None, staging_dir: Path | None = None, pi_models_path: Path | None = None, runner_cmd_factory: Callable[..., list[str]] | None = None) -> FastAPI`
  - Endpoints: `GET /api/v1/health`, `GET /api/v1/presets`, `GET /api/v1/runs`, `GET /api/v1/runs/{run_id}`, `GET /api/v1/runs/{run_id}/events`, `GET /api/v1/runs/{run_id}/stream`, `POST /api/v1/check`, `POST /api/v1/runs`, `POST /api/v1/runs/{run_id}/resume`, `POST /api/v1/runs/{run_id}/report`, `GET /api/v1/runs/{run_id}/artifacts/{rel_path:path}`, plus SPA static file serving from `static_dir` (fallback `index.html` for non-`/api/` routes when built).
  - `cipher_agent.cli`: adds `web --root <dir> [--host 127.0.0.1] [--port 8765] [--allow-non-local]` with strictly lazy `uvicorn` import; `cipher-agent` installed editable into `cipher-agent/.venv` via `uv pip install --no-deps --no-build-isolation -e .`.

**Steps:**
- [ ] **Step 1:** Write failing unit tests in `tests/unit/test_web_api_unit.py` covering:
  - health & error responses (zero API key leakage, including `use_pi_ds_flash` mapping/missing-config 400 and stderr redaction)
  - presets, listing/detailing runs (including partial/empty-arms runs, missing `checkpoints.sqlite` never creating DB, read-only locked SQLite graceful degradation, interrupted checkpoint detection)
  - path-traversal, symlink-escape, and disallowed-extension rejection on `/artifacts/`
  - `POST /api/v1/check` multipart-only preflight (rejects path traversal/unknown fields, zero files in `runs_root`, temp cleanup)
  - `POST /api/v1/runs` validation (`run_id` invalid 400 / duplicate 409, invalid `rounds`/`input_diff`/`budget_json` 400/422, staging outside `runs_root`, basename sanitization)
  - real short-lived subprocess launch + `409 Conflict` active lock + stale PID recovery + lock release after exit
  - `POST /api/v1/runs/{id}/resume` mapping `approve` (`--approve`), `approve_all` (`--approve-all`), and `reject` (no approve flag)
  - SSE event streaming and verifying `cli check` imports neither `torch` nor `fastapi`/`uvicorn`.
- [ ] **Step 2:** Implement `web/{__init__,schemas,reader,manager,app}.py` and add lazy `web` subcommand to `cli.py`.
- [ ] **Step 3:** Run `ruff check .`, `mypy`, and `pytest -v`; verify 100% green.

---

### Task W2: React + TypeScript + Vite Interactive Workbench Frontend

**Files:**
- Create: `cipher-agent/frontend/package.json`
- Create: `cipher-agent/frontend/tsconfig.json`
- Create: `cipher-agent/frontend/vite.config.ts` (builds into `../src/cipher_agent/web/static`, dev proxy `/api` -> `http://127.0.0.1:8765`)
- Create: `cipher-agent/frontend/index.html`
- Create: `cipher-agent/frontend/src/main.tsx`
- Create: `cipher-agent/frontend/src/types/api.ts` (strict TypeScript types mirroring `web/schemas.py`)
- Create: `cipher-agent/frontend/src/api/client.ts` (typed fetch + SSE EventSource helper)
- Create: `cipher-agent/frontend/src/styles/app.css` (clean light academic laboratory dashboard theme, `tabular-nums`, responsive layout)
- Create: `cipher-agent/frontend/src/components/Sidebar.tsx` (navigation + live runs list with status pills & refresh)
- Create: `cipher-agent/frontend/src/components/NewRunView.tsx` (file drag/upload for PDF/source + optional KAT, preset selector, device/rounds/diff/gate controls, preflight `check` preview + launch)
- Create: `cipher-agent/frontend/src/components/LiveMonitorView.tsx` (8-node LangGraph pipeline diagram with live status, approval interrupt card with Approve/Approve All/Reject actions, streaming `state_trace.jsonl` timeline highlighting KAT repair diffs)
- Create: `cipher-agent/frontend/src/components/ResultsDashboardView.tsx` (attempt selector for multi-attempt history, cipher spec & KAT verification cards, Innovation 1 Cov_k table + interactive Recharts DEV accuracy/BCE curves & TEST Wilson CI bar chart, Innovation 2 interactive frontier curve with r_rand marker + public unmix + peeler probe table + fusion dynamics & peel-exact drift chart, artifact download links & inline report.html preview button, graceful empty states for empty `arms` such as `live-dsflash-uknit-5080-01` & `live-dsflash-speck64-02`)
- Create: `cipher-agent/frontend/src/components/CompareRunsView.tsx` (cross-run side-by-side comparison table & bar/frontier overlay chart for selected historical runs)
- Create: `cipher-agent/frontend/src/App.tsx`
- Modify: `cipher-agent/.gitignore` (add `frontend/node_modules/` and keep built static dist tracked or ignored consistently — ignore `frontend/node_modules/`, commit clean built static bundle or document build; we will ignore `frontend/node_modules/` and commit `frontend/` source + verified `web/static/` so `cipher-agent web` works immediately out of the box!)

**Steps:**
- [ ] **Step 1:** Initialize `frontend/` config files and install npm packages (`react`, `react-dom`, `recharts`, `lucide-react`, `typescript`, `vite`, `@vitejs/plugin-react`, `@types/react`, `@types/react-dom`) inside `cipher-agent/frontend/`.
- [ ] **Step 2:** Implement typed API client, all 4 views + interactive charts + approval cards + graceful handling of partial/empty-arms runs.
- [ ] **Step 3:** Run `npm run typecheck` and `npm run build` in `cipher-agent/frontend/`; verify `src/cipher_agent/web/static/index.html` and JS/CSS assets are emitted cleanly with zero TypeScript/Vite errors.

---

### Task W3 & W4: Independent Code Review + Live Local Server Verification

1. Dispatch independent read-only `code-review` subagent across all new Web backend + frontend files; fix any Critical/Important findings via `resume`.
2. Controller runs full `ruff check .`, `mypy --strict`, `pytest -v`, `npm run typecheck`, `npm run build`.
3. Controller starts local `127.0.0.1` server against `.worktrees/innovation3-agent/cipher-agent/runs`, verifies HTTP 200 on `/`, `/api/v1/health`, `/api/v1/runs`, `/api/v1/runs/live-dsflash-uknit-5080-01`, `/api/v1/runs/live-dsflash-speck64-02`, and PNG/HTML artifact endpoints, then cleanly stops the test server and reports exact startup command & URL.
