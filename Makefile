PYTHON ?= python3
SMOKE_OUT ?= build/train-smoke

.PHONY: test test-mask hygiene smoke

# SVMINI_TOKENIZER_PATH must point at a local copy of the Qwen3.5-4B tokenizer files.
test:
	$(PYTHON) -m unittest discover -s tests -v

test-mask:
	$(PYTHON) -m unittest discover -s tests -p 'test_masking.py' -v

hygiene:
	$(PYTHON) scripts/hygiene_check.py .

smoke:
	$(PYTHON) scripts/train.py --smoke-local --config configs/sft_s2.json \
		--train-file tests/fixtures/smoke_train.jsonl --out-dir $(SMOKE_OUT)
