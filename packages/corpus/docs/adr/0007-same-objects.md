# 0007. Every text source keeps the same OpenStreetMap objects

Status: Accepted (2026-12-30), not in a release yet

## Context

Release v5.4 has the closed ways of every source, but not the same relations (lakes, forests and parks drawn from
several lines). Descriptions have 45,673, websites 79, Wikipedia and Wikivoyage 42,905. The original runs dropped the
others by mistake: the website run read a relation's area before its tags, and the Wikipedia run took a relation with one
outer ring for a way.

Over the 386 extracts, 573,133 relations with a `wikidata` tag and 98,011 with a website are missing. Most are
boundaries of countries, regions and towns.

## Decision

- One rule for every source: closed ways and relations whose geometry has an area, without `boundary=administrative`. A
  town or a region is too large and too mixed for its text to describe a land use.
- The rule is `extract.SHARED_RULES`. The published rules stay the default until a release uses it, so a rebuild still
  gives the published files.
- Published texts do not move, also those that are only on an administrative boundary.

## Consequences

- The next version gains places, mostly relations with a Wikidata tag. Their texts must be read, split, labelled,
  translated and embedded.
- The three sources can be compared place by place.
- Texts on administrative boundaries stay in the release, but no new ones join them.
