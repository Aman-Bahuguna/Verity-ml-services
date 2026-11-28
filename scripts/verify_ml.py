"""Comprehensive security, optimization, and RAG v2.0 feature verification suite for Verity-ml-services."""
import io
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings, validate_prod_env  # noqa: E402
from main import create_app  # noqa: E402

INTERNAL_KEY = "verity_internal_test_secret_key_32chars_minimum_ok"
USER_A = "6748a1b2c3d4e5f601234567"
USER_B = "6748a1b2c3d4e5f699999999"
USER_RATE = "6748a1b2c3d4e5f688888888"
FILE_STACKS = "6748f0000000000000000001"
FILE_TREES = "6748f0000000000000000002"
FILE_QBANK = "6748f0000000000000000003"


def build_sample_pptx_with_table() -> bytes:
    from pptx import Presentation
    from pptx.util import Inches

    prs = Presentation()
    slide_layout = prs.slide_layouts[1]

    s1 = prs.slides.add_slide(slide_layout)
    s1.shapes.title.text = "Stacks and LIFO Principle"
    s1.placeholders[1].text = (
        "A stack is defined as a linear data structure following Last In First Out (LIFO), "
        "meaning the last element pushed onto the stack is the first element popped.\n"
        "Primary stack operations run in O(1) constant time: push, pop, and peek."
    )
    tbl_shape = s1.shapes.add_table(2, 2, Inches(1), Inches(4), Inches(6), Inches(1.5))
    tbl_shape.table.cell(0, 0).text = "Operation"
    tbl_shape.table.cell(0, 1).text = "Time Complexity"
    tbl_shape.table.cell(1, 0).text = "Push / Pop"
    tbl_shape.table.cell(1, 1).text = "O(1)"

    s2 = prs.slides.add_slide(slide_layout)
    s2.shapes.title.text = "Queues and FIFO Scheduling"
    s2.placeholders[1].text = (
        "A queue follows First In First Out (FIFO) ordering where elements enter at the rear "
        "(enqueue) and leave from the front (dequeue).\n"
        "CPU task scheduling and Breadth First Search (BFS) rely on queues."
    )

    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def run_checks() -> None:
    tmp_dir = tempfile.mkdtemp(prefix="verity_chroma_v2_")
    try:
        cfg = Settings(
            env="test",
            port=8000,
            backend_url="http://localhost:5001,http://localhost:5000",
            ml_service_api_key=INTERNAL_KEY,
            chroma_persist_dir=tmp_dir,
            chroma_collection="verity_test_v2",
            embedding_provider="local",
            llm_provider="extractive",
        )
        app = create_app(cfg)
        client = TestClient(app)
        auth_headers = {"X-Internal-API-Key": INTERNAL_KEY}

        # 1. Health + Security Headers (#17) + Strict CORS (#15) + Internal Auth (#5)
        h_res = client.get("/health")
        assert h_res.status_code == 200 and h_res.json()["version"] == "2.0.0"
        assert client.get("/health", headers={"Origin": "http://localhost:5173"}).status_code == 403
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers=auth_headers).status_code == 200
        print("PASS [1/11]: Health v2.0, CORS lock, internal auth, and /metrics guard verified.")

        # 2. Validation (#7), $-Operator Injection (#9), and Prod Docs Disable (#19)
        inj_res = client.post(
            "/ask",
            headers=auth_headers,
            json={"userId": {"$gt": ""}, "fileId": FILE_STACKS, "question": "test"},
        )
        assert inj_res.status_code == 400
        prod_cfg = Settings(
            env="production",
            port=8000,
            backend_url="https://api.verity.edu",
            ml_service_api_key="live_prod_random_9f8e7d6c5b4a3210fedcba9876543210",
            chroma_persist_dir=tmp_dir,
        )
        assert validate_prod_env(prod_cfg) is True
        prod_client = TestClient(create_app(prod_cfg))
        assert prod_client.get("/docs").status_code == 404
        print("PASS [2/11]: Pydantic validation, $-operator block, and prod /docs disable verified.")

        # 3. Magic-Byte/Macro Defense (#13) + Table-Preserving PPTX/DOCX -> .md (#2)
        assert (
            client.post(
                "/convert",
                headers=auth_headers,
                files={"file": ("evil.pdf", b"<html><script>alert(1)</script></html>", "application/pdf")},
            ).status_code
            == 400
        )
        macro_buf = io.BytesIO()
        with zipfile.ZipFile(macro_buf, "w") as zf:
            zf.writestr("[Content_Types].xml", "<Types/>")
            zf.writestr("word/document.xml", "<w:document/>")
            zf.writestr("word/vbaProject.bin", b"MACRO")
        assert (
            client.post(
                "/convert",
                headers=auth_headers,
                files={"file": ("macro.docx", macro_buf.getvalue(), "application/octet-stream")},
            ).status_code
            == 400
        )

        pptx_bytes = build_sample_pptx_with_table()
        conv_pptx = client.post(
            "/convert",
            headers=auth_headers,
            files={"file": ("Stacks_Queues.pptx", pptx_bytes, "application/octet-stream")},
        )
        assert conv_pptx.status_code == 200
        pptx_md = conv_pptx.json()["markdown"]
        assert "| Operation | Time Complexity |" in pptx_md, "PPTX table must convert to Markdown pipe table"

        docx_path = Path(__file__).resolve().parent.parent.parent / "Verity_Project_Explanation.docx"
        conv_docx = client.post(
            "/convert",
            headers=auth_headers,
            files={"file": ("Verity_Project_Explanation.docx", docx_path.read_bytes(), "application/octet-stream")},
        )
        assert conv_docx.status_code == 200
        assert "|" in conv_docx.json()["markdown"], "DOCX tables must be preserved in Markdown output"
        print("PASS [3/11]: Magic-byte/macro defense + table-preserving PPTX/DOCX -> .md verified.")

        # 4. Ingest Multiple Learner Files + Topic Analysis + Study Cards
        trees_md = (
            "<!-- VERITY_PAGE: 1 -->\n## Binary Search Trees\n"
            "A Binary Search Tree (BST) is a hierarchical tree where every left child is smaller than its parent "
            "and every right child is larger. Search, insertion, and deletion average O(log n) time."
        )
        qbank_md = (
            "<!-- VERITY_PAGE: 1 -->\n## Midterm Question Bank\n"
            "Q1. Why is a stack called LIFO and what are its operations?\n"
            "Q2. What is the average time complexity of Binary Search Tree (BST) lookup?\n"
            "Q3. Explain relativistic frame dragging around Kerr black holes?"
        )

        for fid, fname, md in [
            (FILE_STACKS, "Stacks_Queues.pptx", pptx_md),
            (FILE_TREES, "Trees_Notes.md", trees_md),
            (FILE_QBANK, "Midterm_Questions.txt", qbank_md),
        ]:
            r = client.post(
                "/ingest",
                headers=auth_headers,
                json={"userId": USER_A, "fileId": fid, "fileName": fname, "markdown": md},
            )
            assert r.status_code == 200 and r.json()["chunksCount"] >= 1

        ana = client.post(
            "/analyze",
            headers=auth_headers,
            json={"userId": USER_A, "fileId": FILE_STACKS, "originalName": "Stacks_Queues.pptx", "markdown": pptx_md},
        ).json()
        assert len(ana["topics"]) >= 2

        cards = client.post(
            "/cards",
            headers=auth_headers,
            json={
                "userId": USER_A,
                "fileId": FILE_STACKS,
                "topicName": "Stacks and LIFO Principle",
                "startPage": 1,
                "endPage": 1,
            },
        ).json()["cards"]
        assert len(cards) >= 1 and cards[0]["sourcePage"] == 1
        print("PASS [4/11]: Multi-file ChromaDB /ingest, /analyze, and /cards verified.")

        # 5. Hybrid RRF+MMR /ask + TTL Cache Hit Telemetry + Similarity Gate
        ask_payload = {
            "userId": USER_A,
            "fileId": FILE_STACKS,
            "fileName": "Stacks_Queues.pptx",
            "question": "Why is a stack called LIFO and what are its operations?",
            "history": [],
        }
        ask1 = client.post("/ask", headers=auth_headers, json=ask_payload).json()
        assert ask1["status"] == "ok" and "[p.1]" in ask1["answer"]
        ask2 = client.post("/ask", headers=auth_headers, json=ask_payload).json()
        assert ask2 == ask1
        metrics_snap = client.get("/metrics", headers=auth_headers).json()
        assert metrics_snap["cacheHits"] >= 1, "Repeat /ask must hit TTL cache"

        nm = client.post(
            "/ask",
            headers=auth_headers,
            json={
                "userId": USER_A,
                "fileId": FILE_STACKS,
                "fileName": "Stacks_Queues.pptx",
                "question": "Explain photosynthesis in tropical marine algae",
                "history": [],
            },
        ).json()
        assert nm["status"] == "no_match" and nm["citations"] == []
        print("PASS [5/11]: Hybrid RRF+MMR /ask, O(1) TTL cache hit, and no_match gate verified.")

        # 6. Multi-File Subject RAG (/ask/multi) + SSE Streaming (/ask/stream)
        multi_res = client.post(
            "/ask/multi",
            headers=auth_headers,
            json={
                "userId": USER_A,
                "fileIds": [FILE_STACKS, FILE_TREES],
                "question": "What is the average time complexity of Binary Search Tree BST operations?",
                "history": [],
            },
        ).json()
        assert multi_res["status"] == "ok"
        assert "[Trees_Notes.md, p.1]" in multi_res["answer"]

        stream_res = client.post("/ask/stream", headers=auth_headers, json=ask_payload)
        assert stream_res.status_code == 200
        assert "event: citations" in stream_res.text and "event: token" in stream_res.text and "event: done" in stream_res.text
        print("PASS [6/11]: Multi-file RAG (/ask/multi) and SSE streaming (/ask/stream) verified.")

        # 7. Adaptive MCQ Quiz (/quiz) + Revision Summary & Glossary (/summarize)
        quiz_res = client.post(
            "/quiz",
            headers=auth_headers,
            json={
                "userId": USER_A,
                "fileId": FILE_STACKS,
                "topicName": "Stacks and LIFO Principle",
                "startPage": 1,
                "endPage": 2,
                "count": 3,
            },
        )
        assert quiz_res.status_code == 200
        qs = quiz_res.json()["questions"]
        assert len(qs) >= 1 and len(qs[0]["options"]) == 4 and 0 <= qs[0]["correctIndex"] <= 3

        sum_res = client.post(
            "/summarize",
            headers=auth_headers,
            json={"userId": USER_A, "fileId": FILE_STACKS, "topicName": "Stacks & Queues", "startPage": 1, "endPage": 2},
        )
        assert sum_res.status_code == 200
        sum_body = sum_res.json()
        assert len(sum_body["keyTakeaways"]) >= 1
        glossary_terms = {g["term"] for g in sum_body["glossary"]}
        assert "LIFO" in glossary_terms or "FIFO" in glossary_terms or "BFS" in glossary_terms
        print("PASS [7/11]: Grounded 4-option MCQ /quiz and /summarize + glossary extraction verified.")

        # 8. Question-Bank Auto-Extractor & Grounded Solver (/question-bank)
        qb_res = client.post(
            "/question-bank",
            headers=auth_headers,
            json={
                "userId": USER_A,
                "questionFileId": FILE_QBANK,
                "supportFileIds": [FILE_STACKS, FILE_TREES],
                "markdown": qbank_md,
                "maxQuestions": 5,
            },
        )
        assert qb_res.status_code == 200
        qb = qb_res.json()
        assert qb["totalExtracted"] == 3
        assert qb["answeredCount"] == 2 and qb["unansweredCount"] == 1
        assert qb["items"][2]["status"] == "unanswered_in_material"
        print("PASS [8/11]: Question-bank solver verified (2 grounded answers, 1 out-of-syllabus flagged).")

        # 9. Automated 6-Metric RAG Benchmark (/evaluate) + Feedback (/feedback)
        eval_res = client.post(
            "/evaluate",
            headers=auth_headers,
            json={
                "userId": USER_A,
                "fileId": FILE_STACKS,
                "fileName": "Stacks_Queues.pptx",
                "cases": [
                    {"question": "Why is a stack called LIFO?", "expectedPage": 1, "shouldMatch": True},
                    {"question": "Which scheduling algorithm uses FIFO queues?", "expectedPage": 2, "shouldMatch": True},
                    {"question": "Explain plate tectonics in continental drift", "shouldMatch": False},
                ],
            },
        )
        assert eval_res.status_code == 200
        em = eval_res.json()["metrics"]
        assert em["retrievalHitRate"] == 1.0
        assert em["notFoundAccuracy"] == 1.0
        assert em["groundednessScore"] >= 0.85

        fb = client.post("/feedback", headers=auth_headers, json={"userId": USER_A, "fileId": FILE_STACKS, "helpful": True})
        assert fb.status_code == 200
        assert client.get("/metrics", headers=auth_headers).json()["helpfulRate"] == 1.0
        print("PASS [9/11]: Section-15 6-metric /evaluate benchmark & /feedback telemetry verified.")

        # 10. Per-User Rate Limiter (#11) + Cross-User IDOR Isolation (#6)
        app.state.user_limiter.max_requests = 3
        statuses = [
            client.post(
                "/ask",
                headers=auth_headers,
                json={"userId": USER_RATE, "fileId": FILE_STACKS, "question": f"test rate {i}"},
            ).status_code
            for i in range(4)
        ]
        assert statuses[-1] == 429, f"Expected 429 on burst attempt, got {statuses}"
        app.state.user_limiter.max_requests = 60

        idor_multi = client.post(
            "/ask/multi",
            headers=auth_headers,
            json={"userId": USER_B, "fileIds": [FILE_STACKS, FILE_TREES], "question": "Why is a stack called LIFO?"},
        ).json()
        assert idor_multi["status"] == "no_match"
        print("PASS [10/11]: Sliding-window per-user 429 rate limiter & multi-file IDOR isolation verified.")

        # 11. Cascade Vector Deletion & Cache Invalidation
        del_res = client.delete(f"/files/{FILE_STACKS}?userId={USER_A}", headers=auth_headers)
        assert del_res.status_code == 200 and del_res.json()["deletedCount"] >= 2
        after_del = client.post("/ask", headers=auth_headers, json=ask_payload).json()
        assert after_del["status"] == "no_match", "Deleted file cache & vectors must be purged immediately"
        print("PASS [11/11]: Cascade ChromaDB deletion & immediate TTL cache invalidation verified.\n")
        print("ALL VERITY ML SERVICE v2.0 OPTIMIZATION, FEATURE & SECURITY CHECKS PASSED (11/11).")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    run_checks()
