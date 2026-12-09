.PHONY: install lint test smoke data val final report check

install:
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev]"

lint:
	ruff check src tests

test:
	pytest -q

smoke:  ## whole pipeline on the tiny synthetic fixture, ~10 seconds
	fatebench smoke

data:   ## download (~1 GB, hash-checked) and build the processed dataset
	fatebench download
	fatebench prepare

val:    ## pretrain, train every model, choose settings on validation, freeze
	fatebench run --stage val

final:  ## score the frozen models once on the test clones
	fatebench run --stage test

report:
	fatebench report

check:
	fatebench report --check
