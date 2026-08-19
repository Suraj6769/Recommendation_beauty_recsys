.PHONY: install build serve test eval clean docker

install:
	pip install -r requirements.txt

build:          ## Prepare data, train every model, train the ranker, evaluate
	python scripts/build_artifacts.py --source synthetic

build-fast:     ## Smaller run for a quick smoke check
	python scripts/build_artifacts.py --source synthetic --n-users 2500 --n-items 1800 \
		--ranker-users 800 --eval-users 600

build-amazon:   ## Requires the two files in data/raw/ (see src/data/amazon.py)
	python scripts/build_artifacts.py --source amazon --max-rows 3000000

serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

test:
	pytest -q

eval:
	python scripts/build_artifacts.py --source synthetic --reuse-data

docker:
	docker build -t beauty-recsys . && docker run -p 8000:8000 beauty-recsys

clean:
	rm -rf artifacts/* data/processed/* .pytest_cache __pycache__
