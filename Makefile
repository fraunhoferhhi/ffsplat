CUDA ?= $(shell nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9]*\.[0-9]*\),.*/\1/p')
CUDA_MAJOR = $(firstword $(subst ., ,$(CUDA)))
CUDA_EXTRA = cu$(CUDA_MAJOR)
UV_RUN = uv run --extra $(CUDA_EXTRA)

.PHONY: check-cuda
check-cuda: ## Check the selected CUDA toolkit before installing dependencies
	@bash scripts/check-cuda.sh "$(CUDA)"

.PHONY: install
install: check-cuda ## Install dependencies; select a toolkit with CUDA=12.x or CUDA=13.x
	@echo "🚀 Creating virtual environment using uv"
	@uv sync --locked --extra $(CUDA_EXTRA)
	@$(UV_RUN) pre-commit install

.PHONY: check
check: ## Run code quality tools.
	@echo "🚀 Checking lock file consistency with 'pyproject.toml'"
	@uv lock --locked
	@echo "🚀 Linting code: Running pre-commit"
	@$(UV_RUN) pre-commit run -a
	@echo "🚀 Static type checking: Running ty"
	@$(UV_RUN) ty check
	@echo "🚀 Checking for obsolete dependencies: Running deptry"
	@$(UV_RUN) deptry .

.PHONY: test
test: ## Test the code with pytest
	@echo "🚀 Testing code: Running pytest"
	@$(UV_RUN) python -m pytest

.PHONY: test-quiet
test-quiet: ## Test the code while suppressing noisy deprecation warnings
	@echo "🚀 Testing code (warnings suppressed): Running pytest"
	@$(UV_RUN) python -m pytest -m "not slow" \
		-W ignore::DeprecationWarning \
		-W ignore::PendingDeprecationWarning \
		-W ignore::DeprecationWarning:camorph.* \
		-W ignore::PendingDeprecationWarning:camorph.*

.PHONY: test-quiet-all
test-quiet-all: ## Run the full test suite (including slow tests), with warnings suppressed
	@echo "🚀 Testing code (full suite, warnings suppressed): Running pytest"
	@$(UV_RUN) python -m pytest \
		-W ignore::DeprecationWarning \
		-W ignore::PendingDeprecationWarning \
		-W ignore::DeprecationWarning:camorph.* \
		-W ignore::PendingDeprecationWarning:camorph.*

.PHONY: test-slow
test-slow: ## Run only tests marked as slow
	@echo "🐢 Testing code (slow tests only): Running pytest"
	@$(UV_RUN) python -m pytest -m slow

.PHONY: build
build: clean-build ## Build wheel file
	@echo "🚀 Creating wheel file"
	@uvx --from build pyproject-build --installer uv

.PHONY: clean-build
clean-build: ## Clean build artifacts
	@rm -rf dist

.PHONY: help
help:
	@grep -hE '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

.DEFAULT_GOAL := help
.PHONY: test-viewer test-js test-e2e check-viewer-assets test-acceptance test-visual-parity build-html-viewers e2e-fixtures

test-viewer: test-js check-viewer-assets test-e2e ## Viewer checks: tsc, eslint, vitest, packaged-asset drift, Playwright

test-js:
	npm --prefix html_viewer_gpu run typecheck
	npm --prefix html_viewer_gpu run lint
	npm --prefix html_viewer_gpu run test

test-e2e:
	npm --prefix html_viewer_gpu run test:e2e

check-viewer-assets: ## Fail if packaged viewer assets drift from a clean rebuild
	@hash_assets() { find src/ffsplat/html_viewer_gpu_assets -type f -not -path "*__pycache__*" | sort | xargs sha256sum | sha256sum; }; \
	before=$$(hash_assets); \
	if ! build_log=$$(npm --prefix html_viewer_gpu run build-html 2>&1); then \
		echo "$$build_log"; \
		echo "Viewer build failed."; \
		exit 1; \
	fi; \
	after=$$(hash_assets); \
	if [ "$$before" != "$$after" ]; then \
		echo "Packaged viewer assets drifted from html_viewer_gpu sources;"; \
		echo "the rebuild has refreshed them — review and commit the result."; \
		exit 1; \
	fi
	@echo "Packaged viewer assets match a clean rebuild."

test-acceptance: ## Large-scene viewer acceptance: make test-acceptance ARCHIVES="Truck=/path.sog-xt"
	node html_viewer_gpu/e2e/acceptance.mjs $(ARCHIVES)

test-visual-parity: build-html-viewers ## Compare WebGPU/WebGL2 with gsplat on the committed Chair fixture
	$(UV_RUN) python scripts/run_viewer_visual_parity.py

build-html-viewers:
	npm --prefix html_viewer_gpu run build-html

e2e-fixtures: build-html-viewers ## Regenerate the Playwright fixtures (run by the e2e global setup)
	$(UV_RUN) python scripts/gen_viewer_e2e_fixtures.py --output html_viewer_gpu/e2e/.generated --reuse-archives
