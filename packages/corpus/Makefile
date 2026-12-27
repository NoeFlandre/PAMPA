MUTATION_FLOOR := 0.96
CLI := pampa_corpus
TABLES := pampa_corpus.tables
SKELETON := src/pampa_corpus/publish/templates/card.skeleton
HAS_SPACE := 1
TEST_PROCESSES := 4
HERO := corpus
HERO_OUT := src/pampa_corpus/publish/assets/hero.svg
EXTRAS := explorer
include ../package.mk

# The translation scoring has its own locked libraries. COMET 2.2.7 keeps some of them below the fixed versions, and
# the published scores were made with them. These flaws need input that the script never reads:
#   transformers  a hostile model that runs code or writes files (the models are locked to known commits)
#   protobuf      hostile JSON
#   pyarrow       Arrow IPC files (the script reads our own Parquet files)
#   pyarrow       Brotli data (its input comes from `benchmark-translate` jobs, and `workqueue` writes it in ZSTD)
METRICS := scripts/translation_metrics.py
METRICS_ACCEPTED := \
  PYSEC-2025-217 PYSEC-2026-2288 PYSEC-2026-2289 PYSEC-2026-2290 PYSEC-2026-3929 PYSEC-2026-4174 \
  PYSEC-2026-1805 \
  PYSEC-2026-113 \
  GHSA-9v8h-qqgm-4m35
.PHONY: audit-metrics
audit: audit-metrics
audit-metrics:  ## Known security flaws in the locked libraries of the translation scoring (needs the network)
	uv audit --locked --preview-features audit --script $(METRICS) $(addprefix --ignore ,$(METRICS_ACCEPTED))

# Not part of `check`: it needs the network and osmium. The Rebuild workflow runs it every week. The newest release is
# the one that the figures read (the Card workflow checks that every night).
.PHONY: rebuild-check grow-check grow-live
rebuild-check grow-check grow-live: RELEASE ?= $(shell sed -n 's|^corpus,[^,]*,\([^,]*\),.*|\1|p' ../../figures/releases.csv)
rebuild-check:  ## Rebuild Andorra from its raw inputs and compare it with the newest release (needs the network and osmium)
	uv run pampa-corpus rebuild-check --revision $(RELEASE) \
	  --region andorra --neighbour cataluna --neighbour midi-pyrenees

# Not part of `check` either: it needs the network. The Grow workflow runs it every week.
grow-check:  ## Split the texts of Andorra again, add documents again, and compare with the newest release (needs the network)
	uv run --isolated --extra grow pampa-corpus grow-check --revision $(RELEASE) --region andorra

# From OpenStreetMap France, because Geofabrik refuses machines in a cloud, those of GitHub included.
GROW_WORK ?= /tmp/pampa-grow-live
grow-live:  ## Add the web pages and articles that Andorra has today, on this computer only (needs the network and osmium)
	mkdir -p $(GROW_WORK)
	curl --fail --silent --show-error --location --retry 5 --output $(GROW_WORK)/andorra.osm.pbf \
	  https://download.openstreetmap.fr/extracts/europe/andorra-latest.osm.pbf
	uv run --isolated --extra grow pampa-corpus grow --revision $(RELEASE) --region andorra \
	  --pbf $(GROW_WORK)/andorra.osm.pbf --work $(GROW_WORK)
