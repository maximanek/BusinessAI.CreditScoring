.PHONY: check lint test up

# Full local gates, run inside the same image the app ships in.
check:
	docker compose build app
	docker compose run --rm --no-deps app make lint test

lint:
	ruff check .
	ruff format --check .

test:
	pytest -q

up:
	docker compose up --build
