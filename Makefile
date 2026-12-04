.PHONY: run test local
run:        ## one command: build container, run tests at build, then demo + benchmark
	docker build -t yubi-bond-engine . && docker run --rm -v "$(PWD)/out:/app/out" yubi-bond-engine
test:
	PYTHONPATH=src python3 -m pytest -q tests
local:      ## no Docker: pinned venv
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && PYTHONPATH=src .venv/bin/python -m bondengine demo
