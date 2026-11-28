# MeMo dev tasks. Works with GNU make on Windows (choco install make uv) and on Linux/macOS.
# Python deps are managed by uv (backend/pyproject.toml + backend/uv.lock).
#
#   make setup      install backend (with CUDA torch) + frontend deps
#   make dev        run backend + frontend together
#   make help       list everything

BACKEND_PORT ?= 8080
MEMORY_PORT  ?= 8001
OLLAMA_URL   ?= http://localhost:11434
CKPT         ?=

.DEFAULT_GOAL := help
.PHONY: help setup setup-backend setup-backend-cpu setup-frontend lock dev backend frontend \
        test lint format build check memory-server ollama-check clean

help:
	@echo Setup
	@echo   make setup              uv sync with CUDA torch + GPU extras, and frontend npm install
	@echo   make setup-backend-cpu  backend without torch: UI, synthesis and eval against running servers
	@echo   make lock               re-resolve backend/uv.lock after editing pyproject.toml
	@echo Run
	@echo   make dev                backend on port $(BACKEND_PORT) + frontend on port 5173, in parallel
	@echo   make backend            only the FastAPI backend
	@echo   make frontend           only the Vite dev server
	@echo   make memory-server CKPT=path/to/checkpoint   serve a trained Memory model on port $(MEMORY_PORT)
	@echo   make ollama-check       list the models Ollama is serving
	@echo Quality
	@echo   make check              lint + tests + frontend typecheck/build
	@echo   make test / lint / format / build
	@echo   make clean              remove caches and the frontend build

# ---------------------------------------------------------------- setup
setup: setup-backend setup-frontend

setup-backend:
	cd backend && uv sync --extra gpu

setup-backend-cpu:
	cd backend && uv sync

setup-frontend:
	cd frontend && npm install

lock:
	cd backend && uv lock

# ---------------------------------------------------------------- run
dev:
	$(MAKE) -j2 backend frontend

# no --reload: on Windows it switches uvicorn to a selector event loop, which cannot run subprocesses
backend:
	cd backend && uv run uvicorn memo.api.main:app --port $(BACKEND_PORT)

frontend:
	cd frontend && npm run dev

memory-server:
ifeq ($(CKPT),)
	$(error usage: make memory-server CKPT=backend/data/projects/<pid>/models/<run>/checkpoint-<n>)
endif
	cd backend && uv run python -m memo.serve_memory --model "$(abspath $(CKPT))" --port $(MEMORY_PORT)

ollama-check:
	curl -s $(OLLAMA_URL)/api/tags

# ---------------------------------------------------------------- quality
test:
	cd backend && uv run pytest -q

lint:
	cd backend && uv run ruff check memo tests
	cd backend && uv run ruff format --check memo tests

format:
	cd backend && uv run ruff format memo tests
	cd backend && uv run ruff check --fix memo tests

build:
	cd frontend && npm run build

check: lint test build

clean:
	uv run --no-project python -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for pat in ('**/__pycache__', '**/.pytest_cache', '**/.ruff_cache', 'frontend/dist') for p in pathlib.Path('.').glob(pat) if '.venv' not in p.parts and 'node_modules' not in p.parts]"
