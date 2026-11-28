import json
from pathlib import Path

from schemas import VectorChunk
from services.vector_store import save_chunks, search_chunks


def main():
    # 1. Index artifacts from BOTH previous runs if they exist
    indexed_total = 0
    for path_str in ["./debug_short/chunks.json", "./debug_long/chunks.json"]:
        p = Path(path_str)
        if p.exists():
            print(f"[1/2] Loading {p}...")
            raw = json.loads(p.read_text(encoding="utf-8"))
            chunks = [VectorChunk(**c) for c in raw]
            count = save_chunks(chunks)
            indexed_total += count
            print(f"      Indexed {count} chunks from {path_str}")

    print(f"\n[2/2] Total indexed chunks in local Qdrant: {indexed_total}\n")

    # 2. Test natural language queries across both videos
    queries = [
        # Queries for the Church Service:
        "What illustration did the pastor use involving a white glove?",
        "How can I give my offering or tithe to FCBC?",
        "What was Joel's personal testimony about?",
        "What did the speaker say about looksmaxxing and mala?",
        
        # Queries for the Bryson Childhood Stories video:
        "How did Bo the dog break his tooth?",
        "Why did Bryson get his fingers caught in a door hinge?",
        "What did Bryson say about the 12 mile hike and getting a 3DS?",
        "What secret shortcut did Brody show Bryson in Super Mario 64?",
    ]

    for q in queries:
        print("=" * 80)
        print(f"🔍 QUERY: {q}")
        print("=" * 80)
        hits = search_chunks(q, top_k=2)

        for i, hit in enumerate(hits, start=1):
            source = hit["metadata"].get("filename", "video")
            print(f"  [{i}] Score: {hit['score']} | {source} @ {hit['start_time']}s - {hit['end_time']}s")
            print(f"      Topic: {hit['topic']}")
            print(f"      Summary: {hit['summary'][:160]}...")
            if hit.get("visual_context"):
                print(f"      Visuals: {hit['visual_context'][:140]}")
            print()


if __name__ == "__main__":
    main()