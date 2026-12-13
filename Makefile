PYTHON ?= python
.PHONY: verify figures test
verify:
	$(PYTHON) scripts/check_results.py
	$(PYTHON) scripts/validate_results.py
figures: verify
	$(PYTHON) scripts/report.py
test:
	$(PYTHON) -m unittest discover -s tests -v
