#!/usr/bin/env bash
# Sample API requests for the 20% Milestone Demonstration
set -euo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"

echo "=== 0. Health Check ==="
curl -sS "$BASE_URL/health" | python3 -m json.tool

echo -e "\n=== STEP 1 & 2: Ingest Conversation (Extraction + Append-First Insertion) ==="
curl -sS -X POST "$BASE_URL/v1/interactions" \
  -H "Content-Type: application/json" \
  -d '{
    "user_message": "I am a third-year IT engineering student. I am interested in machine learning systems. I prefer Python for machine learning projects. My goal is to build an efficient LLM memory middleware.",
    "assistant_response": "That sounds like a great BE project focus.",
    "conversation_id": "demo_conv_001"
  }' | python3 -m json.tool

echo -e "\n=== STEP 3: List Stored Memories & Hierarchy ==="
curl -sS "$BASE_URL/v1/memories" | python3 -m json.tool
curl -sS "$BASE_URL/v1/hierarchy" | python3 -m json.tool

echo -e "\n=== STEP 4 & 5: Semantic Search with Weighted Ranking (alpha=0.8, beta=0.2) ==="
SEARCH_JSON=$(curl -sS -X POST "$BASE_URL/v1/memories/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the user'\''s technical interests and preferred language?",
    "top_k": 5,
    "alpha": 0.8,
    "beta": 0.2
  }')
echo "$SEARCH_JSON" | python3 -m json.tool

FIRST_ID=$(echo "$SEARCH_JSON" | python3 -c "import sys, json; r=json.load(sys.stdin)['results']; print(r[0]['memory_id'] if r else '')")
if [ -n "$FIRST_ID" ]; then
  echo -e "\n=== STEP 6: Submit Useful Feedback on $FIRST_ID ==="
  curl -sS -X POST "$BASE_URL/v1/memories/$FIRST_ID/feedback" \
    -H "Content-Type: application/json" \
    -d '{"useful": true, "query": "What are the user'\''s technical interests and preferred language?"}' | python3 -m json.tool

  echo -e "\n=== STEP 7: Re-run Query to Observe Updated Utility Weight & Score ==="
  curl -sS -X POST "$BASE_URL/v1/memories/search" \
    -H "Content-Type: application/json" \
    -d '{
      "query": "What are the user'\''s technical interests and preferred language?",
      "top_k": 5,
      "alpha": 0.8,
      "beta": 0.2
    }' | python3 -m json.tool
fi

echo -e "\n=== Maintenance Placeholder Inspection ==="
curl -sS -X POST "$BASE_URL/v1/maintenance/consolidate" | python3 -m json.tool
