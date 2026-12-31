import json
import os
import tempfile
import time
import unittest

from memory_store import Memory, MemoryStore, TfidfIndex, summarise, tokenize

DAY = 86400


class TfidfTest(unittest.TestCase):
    def test_tokenize_drops_stopwords_and_case(self):
        self.assertEqual(tokenize("The ESP32 and the OLED!"), ["esp32", "oled"])

    def test_relevant_document_scores_higher(self):
        index = TfidfIndex([
            "esp32 reads temperature sensor over i2c",
            "powerlifting squat bench deadlift training",
            "esp32 oled dashboard shows sensor values",
        ])
        scores = index.query("esp32 sensor")
        self.assertGreater(scores[0], scores[1])
        self.assertEqual(scores[1], 0.0)
        self.assertGreater(scores[2], 0.0)

    def test_empty_query_scores_zero(self):
        index = TfidfIndex(["hello world"])
        self.assertEqual(index.query("the and of"), [0.0])


class MemoryTest(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            Memory(text="  ")
        with self.assertRaises(ValueError):
            Memory(text="ok", kind="short-term")
        with self.assertRaises(ValueError):
            Memory(text="ok", importance=1.5)

    def test_importance_decays_with_age(self):
        now = time.time()
        fresh = Memory(text="fresh", importance=0.8, created_at=now)
        old = Memory(text="old", importance=0.8, created_at=now - 60 * DAY)
        self.assertGreater(fresh.effective_importance(now),
                           old.effective_importance(now))
        self.assertLess(old.effective_importance(now), 0.4)

    def test_recalls_boost_importance(self):
        now = time.time()
        memory = Memory(text="x", importance=0.5, created_at=now - 30 * DAY)
        before = memory.effective_importance(now)
        for _ in range(5):
            memory.touch(now)
        self.assertGreater(memory.effective_importance(now), before)


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.store = MemoryStore()
        self.store.add("ESP32 reads a BME280 temperature sensor over I2C.", importance=0.8)
        self.store.add("Powerlifting training happens in the evening.", importance=0.6)
        self.store.add("The OLED shows temperature and humidity.", importance=0.5)

    def test_search_ranks_and_bumps_access(self):
        results = self.store.search("temperature sensor", top_k=2)
        self.assertTrue(results)
        self.assertIn("BME280", results[0][1].text)
        self.assertEqual(results[0][1].access_count, 1)

    def test_search_no_overlap_returns_empty(self):
        self.assertEqual(self.store.search("quantum chromodynamics"), [])

    def test_search_kind_filter(self):
        self.store.add("User likes embedded systems.", kind="semantic")
        results = self.store.search("embedded", kind="semantic")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0][1].kind, "semantic")

    def test_consolidate_creates_semantic(self):
        summary = self.store.consolidate(max_sentences=1)
        self.assertIsNotNone(summary)
        self.assertEqual(summary.kind, "semantic")
        self.assertEqual(len(self.store.all(kind="semantic")), 1)

    def test_consolidate_needs_enough_episodes(self):
        small = MemoryStore()
        small.add("only one thing happened")
        self.assertIsNone(small.consolidate())

    def test_prune_removes_decayed_episodes_only(self):
        now = time.time()
        store = MemoryStore()
        store.add("ancient unimportant note", importance=0.2, now=now - 365 * DAY)
        store.add("ancient fact", kind="semantic", importance=0.2, now=now - 365 * DAY)
        store.add("recent note", importance=0.2, now=now)
        self.assertEqual(store.prune(now=now), 1)
        self.assertEqual(len(store), 2)

    def test_persistence_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "memories.json")
            self.store.save(path)
            loaded = MemoryStore.load(path)
            self.assertEqual(len(loaded), 3)
            texts = {m.text for m in loaded.all()}
            self.assertIn("Powerlifting training happens in the evening.", texts)

    def test_load_rejects_bad_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.json")
            with open(path, "w") as fh:
                json.dump({"version": 99, "memories": []}, fh)
            with self.assertRaises(ValueError):
                MemoryStore.load(path)


class SummariseTest(unittest.TestCase):
    def test_short_text_returned_whole(self):
        self.assertEqual(summarise("One sentence only.", 2), "One sentence only.")

    def test_picks_dense_sentences_in_order(self):
        text = ("Cats sleep all day. Dogs bark at night. "
                "Cats and dogs both need food and water every day.")
        summary = summarise(text, max_sentences=1)
        self.assertIn("Cats and dogs", summary)

    def test_bad_max_sentences(self):
        with self.assertRaises(ValueError):
            summarise("Some text here.", 0)


if __name__ == "__main__":
    unittest.main()
