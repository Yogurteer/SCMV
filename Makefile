# SCMV — common tasks. Run `make help`.
PYTHON ?= python3
CXX ?= g++
NATIVE_SRC := scmv/native/scmv_native.cpp
NATIVE_LIB := scmv/native/libscmv_native.so
# -march=native: the library is tied to the CPU it was compiled on; rebuild per machine.
CXXFLAGS ?= -O3 -march=native -fopenmp -shared -fPIC -std=c++17 -Wall

.PHONY: help venv install native test test-python smoke clean

help:
	@echo "make venv      create .venv and install scmv with dev+security extras"
	@echo "make native    compile $(NATIVE_LIB) (needs g++ with OpenMP and libssl-dev)"
	@echo "make test      run the test suite (native and pure-Python paths)"
	@echo "make smoke     build a 20k synthetic instance and run 50 verified queries (~1 min)"
	@echo "make clean     remove build artefacts and the smoke instance"

venv:
	$(PYTHON) -m venv .venv
	.venv/bin/pip install -U pip
	.venv/bin/pip install -e ".[dev,security]"

native: $(NATIVE_LIB)

$(NATIVE_LIB): $(NATIVE_SRC)
	$(CXX) $(CXXFLAGS) $< -o $@ -lcrypto

test: native
	$(PYTHON) -m pytest

test-python:
	SCMV_NO_NATIVE=1 $(PYTHON) -m pytest

smoke: native
	$(PYTHON) scripts/make_synthetic.py --out data/synth20k --N 20000 --d 768 --train 10000 --queries 50
	$(PYTHON) -m scmv build --config configs/text_100k_d768.json --N 20000 \
	    --train data/synth20k/train.npy --db data/synth20k/db.npy --out runs/smoke20k
	$(PYTHON) -m scmv query --instance runs/smoke20k --queries data/synth20k/queries.npy --limit 50 --verify
	$(PYTHON) -m scmv query --instance runs/smoke20k --queries data/synth20k/queries.npy --limit 50 --verify --variant one-round

clean:
	rm -f $(NATIVE_LIB)
	rm -rf runs/smoke20k .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
