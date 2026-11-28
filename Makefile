# MeMo dev tasks. Works with GNU make on Windows (choco install make) and on Linux/macOS.
#
#   make setup      install backend (with CUDA torch) + frontend deps
#   make dev        run backend + frontend together
#   make help       list everything

ifeq ($(OS),Windows_NT)
  PYTHON   ?= python
  VENV_PY  := .venv\Scripts\python.exe
  NULLDEV  := NUL
else
  PYTHON   ?= python3
  VENV_PY  := .venv/bin/python
  NULLDEV  := /dev/null
endif

BACKEND_PORT ?= 8080
MEMORY_PORT  ?= 8001
OLLAMA_URL   ?= http://localhost:11434
TORCH_INDEX  ?= https://download.pytorch.org/whl/cu128
CKPT         ?=

.DEFAULT_GOAL := help
.PHONY: help setup setup-backend setup-backend-cpu setup-frontend dev backend frontend \
        test lint format build check memory-server ollama-check clean

help:
	@echo Setup
	@echo   make setup              backend venv + CUDA 12.8 torch + GPU extras, and frontend npm install
	@echo   make setup-backend-cpu  backend without torch: UI, synthesis and eval against running servers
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

backend/.venv:
	cd backend && $(PYTHON) -m venv .venv
	cd backend && $(VENV_PY) -m pip install --upgrade pip

setup-backend: backend/.venv
	cd backend && $(VENV_PY) -m pip install torch --index-url $(TORCH_INDEX)
	cd backend && $(VENV_PY) -m pip install -e ".[gpu,dev]"

setup-backend-cpu: backend/.venv
	cd backend && $(VENV_PY) -m pip install -e ".[dev]"

setup-frontend:
	cd frontend && npm install

# ---------------------------------------------------------------- run
dev:
	$(MAKE) -j2 backend frontend

# no --reload: on Windows it switches uvicorn to a selector event loop, which cannot run subprocesses
backend:
	cd backend && $(VENV_PY) -m uvicorn memo.api.main:app --port $(BACKEND_PORT)

frontend:
	cd frontend && npm run dev

memory-server:
ifeq ($(CKPT),)
	$(error usage: make memory-server CKPT=backend/data/projects/<pid>/models/<run>/checkpoint-<n>)
endif
	cd backend && $(VENV_PY) -m memo.serve_memory --model "$(abspath $(CKPT))" --port $(MEMORY_PORT)

ollama-check:
	curl -s $(OLLAMA_URL)/api/tags

# ---------------------------------------------------------------- quality
test:
	cd backend && $(VENV_PY) -m pytest -q

lint:
	cd backend && $(VENV_PY) -m ruff check memo tests
	cd backend && $(VENV_PY) -m ruff format --check memo tests

format:
	cd backend && $(VENV_PY) -m ruff format memo tests
	cd backend && $(VENV_PY) -m ruff check --fix memo tests

build:
	cd frontend && npm run build

check: lint test build

clean:
	$(PYTHON) -c "import pathlib, shutil; [shutil.rmtree(p, ignore_errors=True) for pat in ('**/__pycache__', '**/.pytest_cache', '**/.ruff_cache', 'frontend/dist') for p in pathlib.Path('.').glob(pat) if '.venv' not in p.parts and 'node_modules' not in p.parts]"
