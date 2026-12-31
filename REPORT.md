# Report - agent-memory-store

Date: 2026-12-30
Track: AI agent / automator

## Objective

Build the memory layer an AI agent needs to remember things across
sessions - store, recall by relevance, forget what's stale, distil
episodes into facts - with no external APIs or libraries, so every
piece is understandable.

## How it works

- `memory_store/models.py`: `Memory` dataclass (episodic/semantic,
  importance 0-1, tags, timestamps, access count). Effective
  importance = importance * exp(-age_days/43) + small recall boost,
  so it roughly halves in a month if never recalled.
- `memory_store/tfidf.py`: tokeniser with a small stopword list,
  smoothed idf `log((1+N)/(1+df)) + 1`, unit-normalised sparse
  vectors, cosine similarity.
- `memory_store/store.py`: add/search (score = 0.8*cosine +
  0.2*effective importance, only lexical matches returned, recalls
  bump access count), consolidate episodes into a semantic summary,
  prune decayed episodes, JSON persistence with atomic replace and
  format-version checking.
- `memory_store/summarise.py`: extractive summarisation scoring
  sentences by frequent content words normalised by sqrt(length).
- `main.py`: CLI with `add`, `search`, `list`, `consolidate`, `demo`
  against a JSON db file.

## Tests actually run

`python3 -m unittest discover -s tests` on 2026-12-30:

```
Ran 17 tests in 0.004s
OK
```

Coverage: tokenisation/stopwords, TF-IDF ranking on a small corpus,
empty-query behaviour, memory validation, decay over 60 simulated
days, recall boost, search ranking + access bump, no-overlap search
returning empty, kind filtering, consolidation (including the
not-enough-episodes case), pruning keeping semantic memories,
JSON round-trip, bad-format rejection, summariser sentence choice.

One real bug was caught by the tests during development: the
summariser's per-word average scoring rewarded short sentences over
dense ones; fixed by normalising with sqrt(length).

Demo (`python3 main.py demo`) output is in the README, from an
actual run.

## Limitations (honest)

- Lexical retrieval only - synonyms don't match. Embeddings would
  fix that but defeat the from-scratch purpose.
- Index rebuilt per search; fine at this scale, not a database.
- Decay constants (43-day tau, 0.02/recall boost) are guesses, not
  tuned on real usage data.
- Extractive summaries can read awkwardly.

## Next steps

1. Optional embedding backend behind the same `search` interface.
2. Deduplicate near-identical memories on insert.
3. Expose as an MCP server so an LLM client can call
   add/search/consolidate as tools.
4. Time-based recall weighting (recent episodes rank higher).
