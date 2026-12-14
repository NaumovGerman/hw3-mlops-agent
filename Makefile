.DEFAULT_GOAL := up
CONFIG ?= baseline
CONCURRENCY ?= 4
RUN_ID ?= $(shell date -u +%Y%m%d-%H%M%S)
DC = docker compose
RUN = $(DC) exec -T app python -m

.PHONY: env up health seed test eval dev demo load down chat
env: .env
.env:
	python3 tools/environment.py
up: .env
	$(DC) build app
	$(DC) up -d --wait db
	$(DC) exec -T db psql -v ON_ERROR_STOP=1 -U postgres -d nimbus < nimbus/schema.sql
	CONFIG=$(CONFIG) $(DC) up -d --wait --no-build
health:
	$(RUN) nimbus.cli health
seed:
	$(RUN) nimbus.store seed
test:
	$(RUN) tools.validate_data
	$(RUN) pytest -q
demo:
	@$(RUN) tools.demo $(CONFIG)
eval dev:
	$(DC) exec -T -e RUN_ID=$(RUN_ID) app python -m nimbus.evaluate $@ $(CONFIG)
load:
	$(DC) exec -T -e RUN_ID=$(RUN_ID) app python -m nimbus.evaluate load $(CONFIG) $(CONCURRENCY)
chat:
	$(RUN) nimbus.cli $(ARGS)
down:
	$(DC) down
