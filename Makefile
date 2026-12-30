# The orders of the project. The CI gives these same ones, so what passes here passes there.

SHELL := bash
.SHELLFLAGS := -eu -o pipefail -c
.DEFAULT_GOAL := help

RUN := uv run --no-sync
TOOLS := uv run --locked --only-group security

# Programs that uv.lock does not have, by the digest of their image. They only read, and only Trivy needs the network.
ACTIONLINT := rhysd/actionlint:1.7.12@sha256:b1934ee5f1c509618f2508e6eb47ee0d3520686341fec936f3b79331f9315667
GITLEAKS := ghcr.io/gitleaks/gitleaks:v8.30.1@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f
HADOLINT := hadolint/hadolint:v2.17.0@sha256:fcfb13bca1f605f3eb57d6afe57feb3451d1d4cbdfee1d3bdeeb3e7275b0f569
SEMGREP := semgrep/semgrep:1.190.0@sha256:7addb2e70ff1a67e571b3b5ace219c6148b3cb0ba533008a6e1cf5d6ef164402
TRIVY := aquasec/trivy:0.77.0@sha256:6c905f47039ccead7e05e9c452b9a880e02d5a410d7eb6b70fa71fd9f7f54a36

# The same path inside and outside, and the folder of Git apart, so that they also work in a worktree.
GIT := $(shell git rev-parse --path-format=absolute --git-common-dir)
BOX := docker run --rm --memory 3g --volume "$(CURDIR):$(CURDIR):ro" --volume "$(GIT):$(GIT):ro" --workdir "$(CURDIR)"
OFFLINE := $(BOX) --network none

CXX := g++
NATIVE := cmake -S . -G Ninja -DEDGEFORGE_PYTHON=OFF -DEDGEFORGE_TESTS=ON \
	-DCMAKE_CXX_COMPILER=$(CXX) -DCMAKE_COMPILE_WARNING_AS_ERROR=ON

.PHONY: help
help: ## Tell what there is
	@awk -F ':.*## ' '/^[a-z-]+:.*## / { printf "%-14s%s\n", $$1, $$2 }' $(MAKEFILE_LIST)

.PHONY: setup
setup: ## Install the project for the processor, with its tools
	uv sync --locked --extra cpu

.PHONY: check
check: lint types tidy test native ## What has to pass before a push

.PHONY: format
format: ## Write the code as Ruff and clang-format want it
	$(RUN) ruff check --fix .
	$(RUN) ruff format .
	git ls-files '*.cpp' '*.hpp' | xargs $(RUN) clang-format -i

.PHONY: lint
lint: ## Lock file, rules and format
	uv lock --check
	$(RUN) ruff check .
	$(RUN) ruff format --check .
	git ls-files '*.cpp' '*.hpp' | xargs $(RUN) clang-format --dry-run --Werror

.PHONY: types
types: ## Pyright in its strict mode
	$(RUN) pyright

.PHONY: tidy
tidy: ## clang-tidy over the C++, with the module of Python
	cmake -S . -B build/tidy -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DEDGEFORGE_TESTS=ON \
		-DPython_EXECUTABLE="$(CURDIR)/.venv/bin/python" -Dpybind11_DIR="$$($(RUN) pybind11-config --cmakedir)"
	git ls-files 'native/*.cpp' | xargs $(RUN) clang-tidy --quiet -p build/tidy

.PHONY: test
test: ## Every test that needs no data, no graphics card and no Docker
	$(RUN) pytest

.PHONY: integration
integration: ## The tests of more than one component, still without downloads. The image has its own order
	$(RUN) pytest -m integration --ignore tests/test_image.py

.PHONY: readme
readme: ## Every order that README.md marks as bash, from a clean `build` folder
	orders="$$(awk '/^```$$/ { inside = 0 } inside; /^```bash$$/ { inside = 1 }' README.md)"; \
		test -n "$$orders"; bash -eux -c "$$orders"

.PHONY: native
native: ## The tests of C++ with every sanitizer, for CXX=g++ or CXX=clang++
	for sanitizer in address,undefined thread; do \
		$(NATIVE) -B "build/native/$(CXX)-$$sanitizer" -DCMAKE_BUILD_TYPE=RelWithDebInfo -DEDGEFORGE_SANITIZE="$$sanitizer"; \
		cmake --build "build/native/$(CXX)-$$sanitizer"; \
		ctest --test-dir "build/native/$(CXX)-$$sanitizer" --output-on-failure --no-tests=error; \
	done

.PHONY: instructions
instructions: ## The tests that count instructions with Cachegrind
	$(NATIVE) -B "build/native/$(CXX)-release" -DCMAKE_BUILD_TYPE=Release
	cmake --build "build/native/$(CXX)-release"
	ctest --test-dir "build/native/$(CXX)-release" --label-regex instructions --output-on-failure --no-tests=error

.PHONY: security
security: secrets code advisories licences workflows ## Everything below

.PHONY: secrets
secrets: ## Keys and passwords in the whole history
	$(OFFLINE) $(GITLEAKS) git --no-banner --redact .

.PHONY: code
code: ## Dangerous code: Bandit, our own rules with their examples, and those of Semgrep for Python
	$(TOOLS) bandit --quiet --configfile pyproject.toml --recursive src
	$(OFFLINE) $(SEMGREP) semgrep scan --metrics off --test --config .semgrep/rules.yaml .semgrep/rules.py
	$(BOX) $(SEMGREP) semgrep scan --metrics off --error --config .semgrep/rules.yaml --config p/python src

.PHONY: advisories
advisories: ## Known faults of the dependencies, and unsafe configuration
	mkdir -p build
# With the CUDA profile, because PyPI does not know the versions that end in +cpu. The rest of it is the same.
	uv export --locked --quiet --extra cuda --all-groups --no-emit-project --no-hashes --output-file build/requirements.txt
	sed --quiet 's/^  - id: \(CVE\|GHSA\|PYSEC\)/--ignore-vuln \1/p' .github/trivyignore.yaml | \
		xargs $(TOOLS) pip-audit --strict --no-deps --disable-pip --progress-spinner off --requirement build/requirements.txt
	$(BOX) $(TRIVY) fs --quiet --scanners vuln,misconfig --include-dev-deps --skip-dirs .venv --exit-code 1 \
		--ignorefile .github/trivyignore.yaml .

.PHONY: licences
licences: ## Licences that nobody has read, among what `make setup` installs
	$(BOX) $(TRIVY) --config .github/trivy.yaml rootfs --quiet --scanners license --exit-code 1 .venv

.PHONY: workflows
workflows: ## Mistakes and wide permissions in the workflows, and mistakes in the Dockerfile
	$(OFFLINE) $(ACTIONLINT) -color
	$(TOOLS) zizmor --offline .github
	$(OFFLINE) $(HADOLINT) hadolint Dockerfile

.PHONY: image
image: ## Build the image, use it without network or privileges, and look for faults that already have a fix
	$(RUN) pytest -m integration tests/test_image.py
	mkdir -p build
	docker save --output build/image.tar edgeforge
	$(BOX) $(TRIVY) image --quiet --scanners vuln,secret --ignore-unfixed --severity HIGH,CRITICAL --exit-code 1 \
		--ignorefile .github/trivyignore.yaml --input build/image.tar

.PHONY: findings
findings: ## Fail if CodeQL has found something, or if its reports in the folder RESULTS do not say that it has not
	for report in "$$RESULTS"/*.sarif; do \
		jq --raw-output '.runs[].results[] | .ruleId + ": " + .message.text' "$$report"; \
		jq --exit-status '(.runs | length > 0) and all(.runs[].results[]; false)' "$$report" > /dev/null; \
	done
