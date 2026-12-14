"""End-to-end FastAPI integration tests including server restart persistence."""

from fastapi.testclient import TestClient

from app.main import create_app


def test_end_to_end_pipeline_and_restart_persistence(isolated_settings):
    # First server lifecycle: ingest conversation, search, give feedback
    app_v1 = create_app(isolated_settings)
    with TestClient(app_v1) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["vector_db_available"] is True

        ingest_resp = client.post(
            "/v1/interactions",
            json={
                "user_message": (
                    "I am a third-year IT engineering student. "
                    "I am interested in machine learning systems. "
                    "I prefer Python for machine learning projects."
                ),
                "assistant_response": "Great, Python is widely used for ML systems.",
                "conversation_id": "e2e_conv_01",
            },
        )
        assert ingest_resp.status_code == 201
        ingest_data = ingest_resp.json()
        assert ingest_data["inserted_count"] >= 3
        assert ingest_data["insertion_latency_ms"] >= 0.0
        inserted_ids = ingest_data["memory_ids"]

        # Direct insertion on another topic
        direct_resp = client.post(
            "/v1/memories",
            json={
                "content": "User uses PyTorch and ChromaDB for rapid AI prototyping.",
                "memory_type": "SKILL",
                "topic": "Technical Skills",
                "subtopic": "AI & ML Frameworks",
                "source_id": "e2e_direct",
            },
        )
        assert direct_resp.status_code == 201
        direct_id = direct_resp.json()["memory_ids"][0]

        # Retrieve memories via natural language query
        search_resp = client.post(
            "/v1/memories/search",
            json={
                "query": "What programming language and tools does the user use for ML?",
                "top_k": 5,
                "alpha": 0.8,
                "beta": 0.2,
            },
        )
        assert search_resp.status_code == 200
        search_data = search_resp.json()
        assert search_data["total_results"] >= 3
        assert "Relevant User Memory Context:" in search_data["memory_context"]

        # Submit useful feedback on one retrieved memory
        target_id = direct_id
        fb_resp = client.post(
            f"/v1/memories/{target_id}/feedback",
            json={"useful": True, "query": "What tools for ML?"},
        )
        assert fb_resp.status_code == 200
        fb_data = fb_resp.json()
        assert fb_data["new_utility_weight"] == 0.6

        # Consolidation inspection reports all pending records
        cons_resp = client.post("/v1/maintenance/consolidate")
        assert cons_resp.status_code == 200
        cons_data = cons_resp.json()
        assert cons_data["implemented"] is False
        assert cons_data["pending_count"] == len(inserted_ids) + 1

        # UI route serves HTML cleanly
        ui_resp = client.get("/ui")
        assert ui_resp.status_code == 200
        assert "Memory Layer + Groq Qwen Demo" in ui_resp.text

    # Simulated server restart: brand-new FastAPI app pointing to same persistent dirs
    app_v2 = create_app(isolated_settings)
    with TestClient(app_v2) as client_restarted:
        listed = client_restarted.get("/v1/memories")
        assert listed.status_code == 200
        assert listed.json()["total"] == len(inserted_ids) + 1

        # Verify updated utility weight survived restart
        fetched = client_restarted.get(f"/v1/memories/{direct_id}")
        assert fetched.status_code == 200
        assert fetched.json()["utility_weight"] == 0.6

        # Verify hierarchy survived restart
        hierarchy = client_restarted.get("/v1/hierarchy")
        assert hierarchy.status_code == 200
        assert hierarchy.json()["total_topics"] >= 2

        # Verify search still returns stored memories after restart
        post_restart_search = client_restarted.post(
            "/v1/memories/search",
            json={"query": "machine learning systems and Python", "top_k": 5},
        )
        assert post_restart_search.status_code == 200
        assert post_restart_search.json()["total_results"] >= 2

        # Verify demo reset wipes memories & hierarchy cleanly for fresh reruns
        reset_resp = client_restarted.post("/v1/demo/reset")
        assert reset_resp.status_code == 200
        assert reset_resp.json()["remaining_memories"] == 0
        assert client_restarted.get("/v1/memories").json()["total"] == 0
        assert client_restarted.get("/v1/hierarchy").json()["total_topics"] == 0
