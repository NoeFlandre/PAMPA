# Known errors of the texts

Some texts are not about their place, and some translations are wrong. Nothing is removed: two commands mark them, and
`crosscheck` counts them before each version.

## Texts that are not about their place

`text-issues` writes the last column of `data/`, `text_issue` (from v5.5 on). It is empty for most sentences. For those of a
web page listed in `texts/website/suspect_pages/`, it says what the page showed instead of the place. The list was made
once and nothing is removed. Run the command again when the list changes. A Wikipedia text that is
only edit links gets `edit_footer`.

## Translations that change a fact

`check-translations` reads the whole `data/` and adds four flags. It changes no other value. Run it again after new
translations, because it learns from all of them:

- `invented`: the English has nothing to do with the source (`translate.invented`).
- `number_changed`, `unit_changed`, `direction_changed`: the translation is real, but a fact in it is not
  (`translate.facts`). NLLB does not know the long dash, so 1883 to 1940 becomes 18831940, nor the curly apostrophe, so
  the French "à l'est" (to the east) becomes west.

## The check before a version

`crosscheck` reads `data/` again with the same rules (`pampa_corpus.known_errors`). It refuses a version when:

- an error has no mark. It checks every edit link, and one translation in 16.
- an error is more common than accepted in one source, by a tenth and by 20 rows. It also counts the web pages of someone
  else that the list does not name.

It does not search for `invented` again, and only counts the marks. An error that no rule knows stays unseen.
[What to do when it fails](https://github.com/NoeFlandre/PAMPA/blob/main/CONTRIBUTING.md#a-new-version-of-a-dataset) is in
the guide for contributors.
