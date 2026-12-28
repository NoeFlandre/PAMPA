# The requests

What a reader may ask of the three datasets, each written twice: `before` as the cards said until 2026-12-27, or as a
reader would first write it, and `after` as the cards say now. `measure.py` runs them as they are.

## Corpus

### Sentences of one country, before

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/NoeFlandre/PAMPA-Corpus/data/*/*/*.parquet")
rows.filter(pl.col("country") == "Portugal").select("text", "language").collect()
```

### Sentences of one country, after

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/NoeFlandre/PAMPA-Corpus/data/*/*/*.parquet")
rows.filter(pl.col("region") == "portugal").select("text", "language").collect()
```

### Relevant sentences of one region with their shapes, before

```python
import duckdb

duckdb.sql("""
SELECT s.text, p.osm_tag, p.geometry
FROM 'hf://datasets/NoeFlandre/PAMPA-Corpus/data/wikipedia/*/*.parquet' s
JOIN 'hf://datasets/NoeFlandre/PAMPA-Corpus/labels/lfm25/decisions.parquet' l USING (id)
JOIN 'hf://datasets/NoeFlandre/PAMPA-Corpus/polygons/shapes/*.parquet' p ON p.polygon_id = s.polygon_ids[1]
WHERE s.region = 'afghanistan' AND l.decision = 'yes'
""").fetchall()
```

### Relevant sentences of one region with their shapes, after

```python
import polars as pl

corpus = "hf://datasets/NoeFlandre/PAMPA-Corpus"
here = pl.col("region") == "afghanistan"
sentences = pl.scan_parquet(f"{corpus}/data/wikipedia/*/*.parquet").filter(here)
sentences = sentences.select("id", "text", polygon_id=pl.col("polygon_ids").list.first())
labels = pl.scan_parquet(f"{corpus}/labels/lfm25/decisions.parquet")
relevant = labels.filter(pl.col("decision") == "yes").select("id")
shapes = pl.scan_parquet(f"{corpus}/polygons/shapes/*.parquet").filter(here)
shapes = shapes.select("polygon_id", "osm_tag", "geometry")
sentences.join(relevant, on="id").join(shapes, on="polygon_id").collect()
```

### Relevant sentences of one region, from v5.4 on

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/NoeFlandre/PAMPA-Corpus/data/*/*/*.parquet")
relevant = rows.filter(pl.col("region") == "portugal", pl.col("label_lfm25") == "yes")
relevant.select("text", "language", polygon_id=pl.col("polygon_ids").list.first()).collect()
```

### English text of one source, before

```python
from datasets import load_dataset

files = "data/wikivoyage/*/*.parquet"
rows = load_dataset("NoeFlandre/PAMPA-Corpus", data_files=files, split="train")
rows.select_columns(["id", "text_en", "translation"])
```

### English text of one source, after

```python
import polars as pl

rows = pl.scan_parquet("hf://datasets/NoeFlandre/PAMPA-Corpus/data/wikivoyage/*/*.parquet")
rows.select("id", "text_en", "translation").collect()
```

## Photos

### 100 photos of one country, before

```python
from datasets import load_dataset

photos = load_dataset("NoeFlandre/PAMPA-Photos", "mapillary", split="train", streaming=True)
list(photos.filter(lambda row: row["country"] == "Portugal").take(100))
```

### 100 photos of one country, after

```python
import polars as pl

base = "hf://datasets/NoeFlandre/PAMPA-Photos"
here = pl.col("country") == "Portugal"
index = pl.scan_parquet(f"{base}/index/*.parquet").filter(here, pl.col("status") == "ok")
found = index.select("platform", "photo_id", "shard").collect()
files = found["shard"].value_counts(sort=True).head(5)["shard"]
pl.scan_parquet([f"{base}/data/{file}" for file in files]).filter(here).collect()
```

### Photos that are not 360° panoramas, before

```python
from datasets import load_dataset

flags = load_dataset("NoeFlandre/PAMPA-Photos", "flags", split="train")
flags.filter(lambda row: not row["is_360"])
```

### Photos that are not 360° panoramas, after

```python
import polars as pl

flags = pl.scan_parquet("hf://datasets/NoeFlandre/PAMPA-Photos/flags/*/*.parquet")
flags.filter(~pl.col("is_360")).select("platform", "photo_id").collect()
```

## Assessment

### Answers of the language model for one group of texts, before

```python
from datasets import load_dataset

answers = load_dataset("NoeFlandre/PAMPA-Assessment", "llm_predictions", split="train")
wanted = ("eunis", "yes", "lfm25-dspark-p2fb4856")
answers.filter(lambda row: (row["task"], row["pool"], row["labelling_round"]) == wanted)
```

### Answers of the language model for one group of texts, after

```python
from datasets import load_dataset

file = "eunis/sentences/yes/lfm25/llm/predictions.parquet"
load_dataset("NoeFlandre/PAMPA-Assessment", data_files=file, split="train")
```
