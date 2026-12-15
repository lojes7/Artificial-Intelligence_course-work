# Convenience targets; every target only calls the documented CLI.
PY ?= .venv/bin/python

.PHONY: doctor verify test serve package

doctor:
	$(PY) -m src doctor

verify:
	$(PY) -m src verify

test:
	$(PY) -m pytest -q

serve:
	$(PY) -m src serve

package: verify test
	$(PY) -m src package
