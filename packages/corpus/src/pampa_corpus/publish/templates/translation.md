<!-- headline -->
 $translated sentences have an English translation, and $original are in English already.
<!-- quickstart -->

Read the English text only, whatever the original language:

```python
english = (
    pl.scan_parquet("hf://datasets/$repo_id/data/wikivoyage/*/*.parquet")
    .select("id", "text_en", "translation")
    .collect()
)
```

<!-- section -->

## English translations

[`facebook/nllb-200-3.3B`]($model_url) translated $translated sentences ($distinct distinct texts from $languages source languages):

$kinds

*Table: sentences per `translation` value.*

[`benchmarks/translation/`](https://huggingface.co/datasets/$repo_id/tree/main/benchmarks/translation) chose NLLB-200 3.3B from 17 open models. On the same 730,445 segments, it ranks 2nd on chrF++ (62.5), 4th on COMET-22 (0.877) and 5th on MetricX-24 (3.39), with 11% of the parameters of the largest model. Each sentence is translated alone, with greedy decoding.

`translation_flags` marks the translations that fail a check:

$flags

*Table: translated sentences per failed check.*

Four of the flags mark English that reads well but is wrong:

* `invented`: it has nothing to do with the source. NLLB does this mostly for names, links, coordinates and footnotes.
* `number_changed`: another number, for example 1883–1940 written 18831940.
* `unit_changed`: another unit with the same number, a wrong conversion, or dollars for euros.
* `direction_changed`: French "à l’est" (to the east) translated as west.

To leave them out:

```python
wrong = ["invented", "number_changed", "unit_changed", "direction_changed"]
right = pl.col("translation_flags").list.set_intersection(wrong).list.len() == 0
```

<details>
<summary>More details</summary>

* **Source language.** NLLB translates from the language in `translation_language`. Most of the time, it is the `language` of the row. But a web page gives one `language` to all its sentences, and some of them are in another language. So GlotLID v3 also reads each web sentence. If it finds another language with a probability of $threshold or more, NLLB translates from that language. This is why NLLB translates from more languages than the `language` column has. $redetected of the $languages source languages come only from $redetected_sentences web sentences.
* **Chinese.** Text with more Traditional than Simplified characters is read as Traditional.
* **Not supported.** Latin, Western Frisian, Uzbek in Cyrillic, and romanized Indic and Arabic text.
* **Checks.** They are rules, so they make mistakes: about 9 in 10 of the sentences that `invented`, `number_changed` and `unit_changed` mark are really wrong (40 to 50 read by hand for each). They also miss errors. About 4% of the relevant sentences that pass them all still have a wrong fact (110 read).
* **Length.** The output can have 3 times the tokens of the source, up to 1,020. An output that reaches the limit gets the flag `truncated`.

</details>

<!-- method -->
6. **English translations.** NLLB-200 3.3B ([revision `$model_short`]($model_tree)) translates the other sentences into English, with [CTranslate2](https://github.com/OpenNMT/CTranslate2).
<!-- license -->

* `text_en`: a machine translation, with the license of `text`. The NLLB-200 weights are CC BY-NC 4.0.
