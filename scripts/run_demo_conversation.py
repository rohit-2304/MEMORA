"""Reset demo memory to 0 and replay a scripted multi-turn conversation turn by turn."""

import argparse
from pathlib import Path
import sys

import httpx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.services.memory_engine import MemoryEngine

DEFAULT_PROMPTS = [
    "I am a third-year IT engineering student. I am interested in machine learning systems and I prefer Python for ML projects.",
    "I decided to use FastAPI and ChromaDB for my BE final-year memory middleware project.",
    "My goal is to get an ML systems engineering internship next semester.",
    "What programming language, stack, and goals should I focus on right now?",
    "I also use Docker and PyTorch, and I prefer concise technical explanations.",
]


def run_against_http(base_url: str, prompts: list[str], use_groq: bool) -> None:
    client = httpx.Client(base_url=base_url, timeout=30.0)
    print(f"Resetting memory store on {base_url}...")
    r = client.post("/v1/demo/reset")
    r.raise_for_status()
    print(f"Reset complete (remaining_memories={r.json()['remaining_memories']}).\n")

    history: list[dict] = []
    for idx, prompt in enumerate(prompts, start=1):
        print("=" * 72)
        print(f"TURN {idx}: {prompt}")
        search_resp = client.post(
            "/v1/memories/search",
            json={"query": prompt, "top_k": 5, "alpha": 0.8, "beta": 0.2},
        ).json()
        print(
            f"\n[1] Loaded Memory Context ({search_resp['total_results']} memories, "
            f"{search_resp['retrieval_latency_ms']} ms):"
        )
        print(search_resp["memory_context"])

        assistant_reply = ""
        if use_groq:
            chat_resp = client.post(
                "/v1/demo/groq-chat",
                json={
                    "user_message": prompt,
                    "memory_context": search_resp["memory_context"],
                    "history": history[-8:],
                },
            ).json()
            assistant_reply = chat_resp["reply"]
            print(f"\n[2] Assistant ({chat_resp['model_used']}, {chat_resp['latency_ms']} ms):")
            print(assistant_reply)

        interact_resp = client.post(
            "/v1/interactions",
            json={
                "user_message": prompt,
                "assistant_response": assistant_reply,
                "conversation_id": "scripted_demo_conv",
            },
        ).json()
        print(
            f"\n[3] Extracted & Inserted ({interact_resp['inserted_count']} new via "
            f"{interact_resp['extractor_used']} in {interact_resp['insertion_latency_ms']} ms):"
        )
        for mem, mid in zip(interact_resp["extracted_memories"], interact_resp["memory_ids"]):
            print(f"  - [{mid}] ({mem['memory_type']} | {mem['topic']} > {mem['subtopic']}) {mem['content']}")

        history.append({"role": "user", "content": prompt})
        if assistant_reply:
            history.append({"role": "assistant", "content": assistant_reply})


def run_embedded(prompts: list[str]) -> None:
    engine = MemoryEngine(get_settings())
    try:
        print("Resetting local memory store to 0...")
        engine.reset_all()
        for idx, prompt in enumerate(prompts, start=1):
            print("=" * 72)
            print(f"TURN {idx}: {prompt}")
            search_out = engine.search_memories(query=prompt, top_k=5, alpha=0.8, beta=0.2)
            print(
                f"\n[1] Loaded Memory Context ({search_out.total_results} memories, "
                f"{search_out.retrieval_latency_ms} ms):"
            )
            print(search_out.memory_context)

            candidates, records, extractor_used, _fallback_reason, insert_ms = engine.ingest_interaction(
                user_message=prompt,
                conversation_id="scripted_demo_conv",
            )
            print(
                f"\n[2] Extracted & Inserted ({len(records)} new via {extractor_used} in {insert_ms} ms):"
            )
            for rec in records:
                print(
                    f"  - [{rec.memory_id}] ({rec.memory_type.value} | "
                    f"{rec.topic_name} > {rec.subtopic_name} | status={rec.status.value}) {rec.content}"
                )
    finally:
        engine.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reset MEMORA and replay a scripted multi-turn demo.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Running FastAPI server URL.")
    parser.add_argument("--embedded", action="store_true", help="Run directly against local MemoryEngine without HTTP server.")
    parser.add_argument("--no-groq", action="store_true", help="Skip /v1/demo/groq-chat calls in HTTP mode.")
    args = parser.parse_args()

    if args.embedded:
        run_embedded(DEFAULT_PROMPTS)
    else:
        run_against_http(args.base_url, DEFAULT_PROMPTS, use_groq=not args.no_groq)


if __name__ == "__main__":
    main()
