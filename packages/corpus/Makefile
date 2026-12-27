MUTATION_FLOOR := 0.95
CLI := pampa_corpus
DATASET := NoeFlandre/PAMPA-Corpus
SKELETON := src/pampa_corpus/publish/templates/card.skeleton
HAS_SPACE := 1
HERO := corpus
HERO_OUT := src/pampa_corpus/publish/assets/hero.svg
include ../package.mk

# The translation scoring has its own locked libraries. COMET 2.2.7 keeps some of them below the fixed versions, and
# the published scores were made with them. These flaws need input that the script never reads:
#   transformers  a hostile model that runs code or writes files (the models are locked to known commits)
#   protobuf      hostile JSON
#   pyarrow       Arrow IPC files (the script reads our own Parquet files)
METRICS := scripts/translation_metrics.py
METRICS_ACCEPTED := \
  PYSEC-2025-217 PYSEC-2026-2288 PYSEC-2026-2289 PYSEC-2026-2290 PYSEC-2026-3929 PYSEC-2026-4174 \
  PYSEC-2026-1805 \
  PYSEC-2026-113
.PHONY: audit-metrics
audit: audit-metrics
audit-metrics:  ## Known security flaws in the locked libraries of the translation scoring (needs the network)
	uv audit --locked --preview-features audit --script $(METRICS) $(addprefix --ignore ,$(METRICS_ACCEPTED))
