"""
Run specifically requested tests:
1. 'explain each and every topic'
2. 'next'
3. 'next'
4. 'show outline' (chat & button endpoint)
"""
import os
import sys
import json
from unittest.mock import patch, MagicMock

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

if not os.environ.get("GROQ_API_KEY"):
    os.environ["GROQ_API_KEY"] = "mock_groq_api_key_for_testing"

from app import (
    app, extract_chunks_from_txt, extract_outline_from_txt,
    get_subject_chunks, save_subject_chunks, save_subject_outline, clear_in_memory_index,
    read_metadata, write_metadata
)

def run_tests():
    TEST_SUBJECT_ID = "test-verification-subject"
    subjects = read_metadata()
    if not any(s.get("id") == TEST_SUBJECT_ID for s in subjects):
        subjects.append({"id": TEST_SUBJECT_ID, "name": "Test Verification Subject", "created_at": "2026-11-17T00:00:00Z"})
        write_metadata(subjects)

    sample_path = os.path.join(BASE_DIR, "sample_notes.txt")
    with open(sample_path, "rb") as f:
        raw_bytes = f.read()
    chunks = extract_chunks_from_txt(raw_bytes, "sample_notes.txt")
    outline = extract_outline_from_txt(raw_bytes, "sample_notes.txt")
    for idx, c in enumerate(chunks, 1):
        c["id"] = idx
    save_subject_chunks(TEST_SUBJECT_ID, chunks)
    save_subject_outline(TEST_SUBJECT_ID, outline)
    clear_in_memory_index(TEST_SUBJECT_ID)

    client = app.test_client()

    print("=" * 70)
    print("RUNNING REQUESTED VERIFICATION TESTS")
    print("=" * 70)

    # 1. Test "explain each and every topic"
    with patch("app.get_groq_client", return_value=MagicMock()), \
         patch("app.call_groq_with_retry", return_value="In sample_notes.txt (Page 1), Process States explains the 5 primary process lifecycle states: New, Ready, Running, Waiting, and Terminated.\n\n💡 Study tip: Sketch the process state transition diagram."):
        
        resp1 = client.post("/ask", json={
            "question": "explain each and every topic",
            "subject": TEST_SUBJECT_ID
        })
        d1 = resp1.get_json()
        print("\n--- TEST 1: 'explain each and every topic' ---")
        print(f"Status Code: {resp1.status_code}")
        print(f"Target Topic Index: {d1.get('last_topic_index')}")
        print(f"Answer Preview:\n{d1.get('answer')}")
        print(f"Sources Count: {len(d1.get('sources', []))}")
        assert resp1.status_code == 200
        assert d1.get("last_topic_index") == 0
        assert "Not covered in the notes" not in d1.get("answer")
        assert len(d1.get("sources", [])) > 0
        print("RESULT: PASS")

        # 2. Test "next"
        with patch("app.call_groq_with_retry", return_value="In sample_notes.txt (Page 1), Process Control Block (PCB) contains the process state, program counter, CPU registers, and scheduling information.\n\n💡 Study tip: Flashcard the key fields of a PCB."):
            resp2 = client.post("/ask", json={
                "question": "next",
                "subject": TEST_SUBJECT_ID,
                "last_topic_index": d1.get("last_topic_index")
            })
            d2 = resp2.get_json()
            print("\n--- TEST 2: 'next' ---")
            print(f"Status Code: {resp2.status_code}")
            print(f"Advanced Topic Index: {d2.get('last_topic_index')}")
            print(f"Answer Preview:\n{d2.get('answer')}")
            print(f"Sources Count: {len(d2.get('sources', []))}")
            assert resp2.status_code == 200
            assert d2.get("last_topic_index") == 1
            assert "Not covered in the notes" not in d2.get("answer")
            assert len(d2.get("sources", [])) > 0
            print("RESULT: PASS")

            # 3. Test "next"
            with patch("app.call_groq_with_retry", return_value="In sample_notes.txt (Page 1), Inter-Process Communication (IPC) enables processes to exchange data via Shared Memory or Message Passing.\n\n💡 Study tip: Compare shared memory speed vs message passing isolation."):
                resp3 = client.post("/ask", json={
                    "question": "next",
                    "subject": TEST_SUBJECT_ID,
                    "last_topic_index": d2.get("last_topic_index")
                })
                d3 = resp3.get_json()
                print("\n--- TEST 3: 'next' ---")
                print(f"Status Code: {resp3.status_code}")
                print(f"Advanced Topic Index: {d3.get('last_topic_index')}")
                print(f"Answer Preview:\n{d3.get('answer')}")
                print(f"Sources Count: {len(d3.get('sources', []))}")
                assert resp3.status_code == 200
                assert d3.get("last_topic_index") == 2
                assert "Not covered in the notes" not in d3.get("answer")
                assert len(d3.get("sources", [])) > 0
                print("RESULT: PASS")

    # 4. Test "show outline"
    # A) In Chat
    resp4_chat = client.post("/ask", json={
        "question": "show outline",
        "subject": TEST_SUBJECT_ID
    })
    d4_chat = resp4_chat.get_json()
    print("\n--- TEST 4A: 'show outline' (Chat POST /ask) ---")
    print(f"Status Code: {resp4_chat.status_code}")
    print(f"Answer Preview:\n{d4_chat.get('answer')}")
    assert resp4_chat.status_code == 200
    assert "Topic Outline" in d4_chat.get("answer")
    print("RESULT: PASS")

    # B) Notes Tab Button (GET /subjects/<id>/outline)
    resp4_btn = client.get(f"/subjects/{TEST_SUBJECT_ID}/outline")
    d4_btn = resp4_btn.get_json()
    print("\n--- TEST 4B: 'Show outline' button (GET /subjects/<id>/outline) ---")
    print(f"Status Code: {resp4_btn.status_code}")
    print(f"Extracted Topics Count: {len(d4_btn.get('outline', []))}")
    for item in d4_btn.get("outline", []):
        print(f"  • {item.get('title')} (Page {item.get('page')}, File: {item.get('file')})")
    assert resp4_btn.status_code == 200
    assert len(d4_btn.get("outline", [])) >= 4
    print("RESULT: PASS")

    client.delete(f"/subjects/{TEST_SUBJECT_ID}")

    print("\n" + "=" * 70)
    print("ALL 4 REQUESTED TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)

if __name__ == "__main__":
    run_tests()
