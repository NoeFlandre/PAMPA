MUTATION_FLOOR := 0.92
CLI := pampa_photos
TABLES := pampa_photos.tables
SKELETON := dataset/card.skeleton
HAS_SPACE := 1
TEST_PROCESSES := 4
HERO := photos
HERO_OUT := dataset/assets/pipeline.svg
include ../package.mk

# Not part of `check`: it needs the network and the image model. The Rebuild samples workflow runs it every week.
.PHONY: rebuild-check
rebuild-check: export PHOTOS_WORK ?= /tmp/pampa-photos
rebuild-check: export CODE_COMMIT ?= $(shell git rev-parse HEAD)
rebuild-check:  ## Make the published columns of a few photos again and compare them (needs the network and 9 GB of memory)
	uv run --isolated --no-dev --group embed pampa-photos rebuild-check --region luxembourg
