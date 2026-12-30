# 0008. Wikipedia editions close to a language of SaT are split too

Status: Accepted (2026-12-30), not in a release yet

## Context

SaT was trained on 85 languages. The first runs compared the code of a Wikipedia edition with SaT's codes, letter for letter,
and left out the others ([ADR 0005](0005-unsplit-texts.md)). `simple` is English and `nn` is Norwegian, but neither
code is in SaT's list ([#360](https://github.com/NoeFlandre/PAMPA/issues/360)).

In v5.4, 342,781 articles of `texts/wikipedia` are in such editions. 124,599 of them (36%) are in a language that SaT knows
under another code, or in one close to it:

| Edition | Articles |
| --- | --- |
| Egyptian Arabic (`arz`) | 53,882 |
| Serbo-Croatian (`sh`), Croatian (`hr`), Bosnian (`bs`) | 21,883 |
| Simple English (`simple`) | 10,516 |
| Nynorsk (`nn`) | 9,961 |
| South Azerbaijani (`azb`) | 9,942 |
| Cantonese (`zh-yue`) | 6,730 |
| Belarusian, classical spelling (`be-tarask`) | 4,279 |
| Western Punjabi (`pnb`) | 4,063 |
| Central Kurdish (`ckb`) | 3,343 |

All of them name a polygon of the release. For 4,469 polygons they are the first text.

## Decision

- These 11 editions (`split.CLOSE_EDITIONS`) are split like the 85, from the text that the release already has.
- They go through the same jobs as the texts of the new places. An article that has sentences in `data/` is left out.
- Each keeps the language of its edition. NLLB translates Serbo-Croatian as Croatian. It does not know Western Punjabi, whose
  rows stay `unsupported`.
- The other editions stay out: Chechen, Tatar, Southern Min and about 290 more.
- New articles are still read in the 85 languages only.

## Consequences

- The gain is mostly more text for places that have some.
- Many articles in Egyptian Arabic are short: half of those in a sample have fewer than 100 characters.
- The relevance benchmark does not cover most of these languages, so their labels are not validated.
