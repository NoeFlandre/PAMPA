MUTATION_FLOOR := 0.92
CLI := pampa_photos
TABLES := pampa_photos.tables
SKELETON := dataset/card.skeleton
HAS_SPACE := 1
TEST_PROCESSES := 4
JOB_ENVS := scripts/g5k/caption-env scripts/g5k/lfm-env
HERO := photos
HERO_OUT := dataset/assets/pipeline.svg
include ../package.mk

.PHONY: pinned-common
check: pinned-common
pinned-common:  ## The caption workers still run with the commit of packages/common their environments pin
	scripts/check_pinned_common.sh $(JOB_ENVS)
