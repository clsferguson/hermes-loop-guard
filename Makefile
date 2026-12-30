HERMES_SRC ?=
PY := .venv-test/bin/python

.PHONY: venv test baseline hashes clean

venv:
	python -m venv .venv-test
	$(PY) -m pip install -q pytest ruamel.yaml pydantic requests httpx

test:
	env -u HERMES_DELEGATED_CHILD_CONTEXT -u HERMES_KANBAN_DB \
	  HERMES_SRC="$(HERMES_SRC)" PYTHONPATH=$(CURDIR) $(PY) -m pytest tests -q

baseline:
	mkdir -p .harness-tmp
	env -u HERMES_DELEGATED_CHILD_CONTEXT -u HERMES_KANBAN_DB \
	  HERMES_SRC="$(HERMES_SRC)" PYTHONPATH=$(CURDIR) $(PY) -m harness.run_baseline \
	  --hermes-src "$(HERMES_SRC)" --out .harness-tmp/baseline-results.json

hashes:
	sha256sum fixtures/synthetic/*.json fixtures/v3/*.json

clean:
	rm -rf .venv-test .pytest_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
