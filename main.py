"""CLI: keep memories in a JSON file, recall them by meaning-ish words.

Examples:
    python3 main.py --db memories.json add "Prat trains legs on Monday" --importance 0.8
    python3 main.py --db memories.json search "leg day training"
    python3 main.py demo
"""
import argparse
import os
import sys

from memory_store import MemoryStore


def _load(path):
    return MemoryStore.load(path) if os.path.exists(path) else MemoryStore()


def _show(results):
    if not results:
        print("no matching memories")
    for score, memory in results:
        print(f"[{score:.3f}] ({memory.kind}, imp={memory.effective_importance():.2f}) "
              f"{memory.text}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="memories.json", help="JSON store file")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("add")
    p.add_argument("text")
    p.add_argument("--kind", choices=["episodic", "semantic"], default="episodic")
    p.add_argument("--importance", type=float, default=0.5)
    p.add_argument("--tags", default="", help="comma separated")

    p = sub.add_parser("search")
    p.add_argument("query")
    p.add_argument("--top-k", type=int, default=5)

    sub.add_parser("list")
    sub.add_parser("consolidate")
    sub.add_parser("demo")

    args = parser.parse_args(argv)
    try:
        if args.cmd == "demo":
            store = MemoryStore()
            for text, imp in [
                ("Prat is building an ESP32 sensor dashboard for his ECE project.", 0.8),
                ("The ESP32 reads a BME280 over I2C and shows temperature on an OLED.", 0.7),
                ("Prat trains powerlifting in the evening and squats heavy on Mondays.", 0.6),
                ("He applied to embedded internships in Delhi and remote roles.", 0.9),
                ("The OLED dashboard refreshes every two seconds to save power.", 0.5),
            ]:
                store.add(text, importance=imp)
            print("query: ESP32 sensor OLED dashboard")
            _show(store.search("ESP32 sensor OLED dashboard", top_k=3))
            print("\nquery: powerlifting training")
            _show(store.search("powerlifting training", top_k=2))
            summary = store.consolidate(max_sentences=2)
            print("\nconsolidated semantic memory:")
            print(" ", summary.text if summary else "(not enough episodes)")
            return 0

        store = _load(args.db)
        if args.cmd == "add":
            tags = [t.strip() for t in args.tags.split(",") if t.strip()]
            memory = store.add(args.text, kind=args.kind,
                               importance=args.importance, tags=tags)
            store.save(args.db)
            print(f"stored {memory.id}: {memory.text}")
        elif args.cmd == "search":
            _show(store.search(args.query, top_k=args.top_k))
            store.save(args.db)  # access counts changed
        elif args.cmd == "list":
            for memory in store.all():
                print(f"{memory.id} ({memory.kind}) {memory.text}")
            print(f"{len(store)} memories in {args.db}")
        elif args.cmd == "consolidate":
            summary = store.consolidate()
            if summary is None:
                print("not enough episodic memories to consolidate yet")
            else:
                store.save(args.db)
                print("semantic summary:", summary.text)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
