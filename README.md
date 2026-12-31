# agent-memory-store

A small long-term memory for AI agents, written from scratch to
understand how these systems work under the hood. No embeddings API,
no vector DB - just TF-IDF I implemented myself, importance decay,
and extractive summarisation. Standard library only.

I'm a 2nd-year ECE student at DTU building embedded + AI side
projects; this one is the "how would an agent remember things between
sessions" experiment.

## Ideas in here

- **Two memory kinds.** *Episodic* = things that happened.
  *Semantic* = facts distilled from episodes.
- **TF-IDF retrieval** (`memory_store/tfidf.py`): documents and query
  become sparse tf*idf vectors, ranked by cosine similarity. Ranking
  is 80% lexical relevance + 20% current importance.
- **Importance decay** (`memory_store/models.py`): importance decays
  exponentially with age (roughly halves in a month), but every
  recall bumps it back up a little, so useful memories stick around.
- **Consolidation** (`memory_store/summarise.py` + `store.py`):
  episodic memories get distilled into one semantic summary by
  extractive summarisation - pick the sentences carrying the most
  frequent content words, keep original order.
- **Pruning:** decayed episodic memories below a threshold get
  dropped; semantic ones are kept.
- **Persistence:** plain JSON file, written atomically (tmp + rename)
  so a crash mid-save doesn't corrupt the store.

## Run it

```bash
python3 main.py demo
python3 main.py --db memories.json add "Prat trains legs on Monday" --importance 0.8
python3 main.py --db memories.json search "leg day training"
python3 main.py --db memories.json list
python3 main.py --db memories.json consolidate
python3 -m unittest discover -s tests -v
```

Sample output (real run, 2026-12-30):

```
$ python3 main.py demo
query: ESP32 sensor OLED dashboard
[0.566] (episodic, imp=0.82) Prat is building an ESP32 sensor dashboard for his ECE project.
[0.364] (episodic, imp=0.72) The ESP32 reads a BME280 over I2C and shows temperature on an OLED.
[0.324] (episodic, imp=0.52) The OLED dashboard refreshes every two seconds to save power.

query: powerlifting training
[0.400] (episodic, imp=0.62) Prat trains powerlifting in the evening and squats heavy on Mondays.

consolidated semantic memory:
  Prat is building an ESP32 sensor dashboard for his ECE project. The ESP32 reads a BME280 over I2C and shows temperature on an OLED.
```

## Limitations

- TF-IDF is lexical: "leg day" won't match "squats" unless words
  overlap. Real systems use embeddings for that; this is the
  from-scratch learning version.
- The index is rebuilt on every search - fine for hundreds of
  memories, not for millions.
- Summarisation is extractive, so summaries are stitched-together
  original sentences, not rewritten facts.

MIT licensed.
