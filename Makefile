PYTHON ?= python

.PHONY: install test check dashboard integration firmware hardware
install:
	$(PYTHON) -m pip install -r requirements.txt
test:
	$(PYTHON) -m pytest -q
check:
	$(PYTHON) tools/verify_repository.py
dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py
integration:
	$(PYTHON) -m verification.integration
firmware:
	pio run
hardware:
	pio run --project-dir hardware/live_motor -e esp32dev
