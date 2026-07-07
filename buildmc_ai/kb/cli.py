from pathlib import Path

from buildmc_ai.config import load_config, get_data_dir
from buildmc_ai.kb.knowledge_base import KnowledgeBase


def main():
    config = load_config()
    data_dir = get_data_dir()
    raw_path = data_dir / "raw" / "crawl.json"

    kb = KnowledgeBase(
        documents_path=config.knowledge_base.documents_path,
        vector_db_path=config.knowledge_base.vector_db_path,
    )
    kb.load()

    if raw_path.exists():
        kb.ingest_from_raw(
            str(raw_path),
            chunk_size=config.knowledge_base.chunk_size,
            chunk_overlap=config.knowledge_base.chunk_overlap,
        )
    else:
        print(f"[kb] no raw crawl found at {raw_path}; run crawler first")
        return

    print("\nKnowledge base ready. Type a question or 'quit' to exit.")
    while True:
        question = input("Query: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            break
        results = kb.query(question, top_k=3)
        if not results:
            print("No relevant knowledge found.")
            continue
        for i, (text, score) in enumerate(results, 1):
            print(f"\n--- Result {i} (score: {score:.3f}) ---")
            print(text[:800])


if __name__ == "__main__":
    main()
