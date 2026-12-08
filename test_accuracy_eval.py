"""
SYNAPSE AI Retrieval & Grounding Accuracy Benchmark
===================================================
Uses a manually verified 4-page multi-module PDF (`eval_dataset.json`) built dynamically
via PyMuPDF to measure actual, reproducible metrics:
- PDF text extraction & 1-based page-number preservation
- Chunking integrity
- Retrieval Precision@K and Recall@K (K=3)
- Source Citation Accuracy
- With `--live` (uses real Groq API from .env): Answer Correctness, Groundedness,
  and Out-of-Scope Refusal Accuracy.
"""

import json
import os
import sys

import pymupdf

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app import (
    app,
    extract_from_pdf,
    retrieve_top_chunks,
    save_subject_chunks,
    save_subject_outline,
)


def build_benchmark_pdf(pages_spec) -> bytes:
    doc = pymupdf.open()
    for p in pages_spec:
        page = doc.new_page()
        page.insert_text((72, 72), f"{p['title']}\n\n{p['text']}", fontsize=11)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def run_benchmark(live_llm: bool = False) -> int:
    with open(os.path.join(BASE_DIR, "eval_dataset.json"), "r", encoding="utf-8") as f:
        dataset = json.load(f)

    pdf_bytes = build_benchmark_pdf(dataset["pages"])
    chunks, outline, stats = extract_from_pdf(pdf_bytes, "benchmark_notes.pdf")

    print("=" * 70)
    print("SYNAPSE AI ACCURACY BENCHMARK REPORT")
    print("=" * 70)
    print(f"Benchmark PDF pages: {stats['pages_total']} | Extracted text pages: {stats['pages_read_as_text']} | Chunks: {len(chunks)}")

    # 1. Verify page-number preservation
    extracted_pages = sorted({c["page"] for c in chunks})
    expected_all_pages = [p["page"] for p in dataset["pages"]]
    page_preservation_ok = extracted_pages == expected_all_pages
    print(f"Page-number preservation: {'PASS' if page_preservation_ok else 'FAIL'} (extracted={extracted_pages})")

    # 2. Measure Retrieval Precision@3, Recall@3, and Source Citation Accuracy
    k = 3
    precision_scores = []
    recall_scores = []
    top1_citation_hits = 0

    for item in dataset["in_scope_queries"]:
        q = item["question"]
        expected_pages = set(item["expected_pages"])
        top_chunks, max_sim = retrieve_top_chunks(q, chunks, top_k=k)
        retrieved_pages = [c["page"] for c in top_chunks]

        hits = sum(1 for p in retrieved_pages if p in expected_pages)
        prec_k = hits / max(1, len(retrieved_pages))
        rec_k = len(set(retrieved_pages) & expected_pages) / len(expected_pages)
        precision_scores.append(prec_k)
        recall_scores.append(rec_k)
        if retrieved_pages and retrieved_pages[0] in expected_pages:
            top1_citation_hits += 1

        print(f"  Q: {q[:55]}... -> top pages={retrieved_pages}, expected={sorted(expected_pages)}, P@{k}={prec_k:.2f}, R@{k}={rec_k:.2f}")

    avg_p = sum(precision_scores) / len(precision_scores)
    avg_r = sum(recall_scores) / len(recall_scores)
    cite_acc = top1_citation_hits / len(dataset["in_scope_queries"])

    # Out-of-scope retrieval rejection check
    oos_zero_or_low = 0
    for item in dataset["out_of_scope_queries"]:
        _, max_sim = retrieve_top_chunks(item["question"], chunks, top_k=k)
        if max_sim == 0.0:
            oos_zero_or_low += 1
    oos_ret_acc = oos_zero_or_low / len(dataset["out_of_scope_queries"])

    print("-" * 70)
    print(f"Measured Retrieval Precision@{k} (filtered): {avg_p:.2%}")
    print(f"Measured Retrieval Recall@{k}:              {avg_r:.2%}")
    print(f"Top-1 Source Citation Accuracy:          {cite_acc:.2%}")
    print(f"Out-of-Scope Retrieval Rejection:        {oos_ret_acc:.2%}")

    if live_llm:
        client = app.test_client()
        sub_id = client.post("/subjects", json={"name": "Live Eval Subject"}).get_json()["id"]
        try:
            for idx, c in enumerate(chunks, 1):
                c["id"] = idx
            save_subject_chunks(sub_id, chunks)
            save_subject_outline(sub_id, outline)

            ans_correct = 0
            grounded = 0
            for item in dataset["in_scope_queries"]:
                resp = client.post("/ask", json={"subject": sub_id, "question": item["question"]}).get_json()
                ans = resp.get("answer", "")
                srcs = resp.get("sources", [])
                kw_hits = sum(1 for kw in item["expected_keywords"] if kw.lower() in ans.lower())
                if kw_hits >= max(1, len(item["expected_keywords"]) // 2):
                    ans_correct += 1
                if srcs and any(s.get("page") in item["expected_pages"] for s in srcs):
                    grounded += 1

            refusal_hits = 0
            for item in dataset["out_of_scope_queries"]:
                resp = client.post("/ask", json={"subject": sub_id, "question": item["question"]}).get_json()
                if "not covered in the notes" in resp.get("answer", "").lower():
                    refusal_hits += 1

            print("-" * 70)
            print(f"Live LLM Answer Keyword Correctness:     {ans_correct}/{len(dataset['in_scope_queries'])} ({ans_correct/len(dataset['in_scope_queries']):.2%})")
            print(f"Live LLM Source-Page Groundedness:       {grounded}/{len(dataset['in_scope_queries'])} ({grounded/len(dataset['in_scope_queries']):.2%})")
            print(f"Live LLM Out-of-Scope Refusal Accuracy:  {refusal_hits}/{len(dataset['out_of_scope_queries'])} ({refusal_hits/len(dataset['out_of_scope_queries']):.2%})")
        finally:
            client.delete(f"/subjects/{sub_id}")
    else:
        print("(Run with --live to also measure live Groq Answer Correctness, Groundedness & Refusal Accuracy)")

    print("=" * 70)
    return 0 if (page_preservation_ok and avg_r >= 0.75 and cite_acc >= 0.75) else 1


if __name__ == "__main__":
    sys.exit(run_benchmark(live_llm="--live" in sys.argv))
