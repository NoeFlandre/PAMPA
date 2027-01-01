MUTATION_FLOOR := 0.945
CLI := pampa_assessment
TABLES := pampa_assessment.tables
SKELETON := src/pampa_assessment/assets/card.skeleton
HERO := assessment
HERO_OUT := src/pampa_assessment/assets/pipeline.svg
EXTRAS := labelling
include ../package.mk

# Not part of `check`: it needs the network. The Rebuild samples workflow runs it every week. A pool of sentences for each
# map, and one of photos.
.PHONY: rebuild-check
rebuild-check:  ## Make three published pools again and compare them (needs the network)
	uv run --isolated --no-dev --extra rebuild --extra labelling --extra location \
	  pampa-assessment rebuild-check --work /tmp/pampa-assessment --region estonia \
	  --pool worldcover/sentences/yes/lfm25 --pool eunis/sentences/yes/gemma4 --pool eunis/photos/gemma4
