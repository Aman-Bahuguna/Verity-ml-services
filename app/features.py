"""
Advanced Academic ML & Evaluation Capabilities for Verity-ml-services:
1. Multi-File Subject RAG (/ask/multi) — FR12
2. Streaming Grounded SSE Chat (/ask/stream)
3. Adaptive MCQ / Quiz Generator (/quiz)
4. Revision Summary, Takeaways & Technical Glossary (/summarize)
5. Question-Bank Auto-Extractor & Grounded Solver (/question-bank) — Section 7.5 & 16
6. RAG 6-Metric Quality Evaluator (/evaluate) — Section 15
"""
import json
import re
import time
from typing import Any, Iterator, Optional

from app.markdown_converter import parse_page_anchored_markdown
from app.rag import (
    BULLET_STRIP_RE,
    CITATION_TAG_RE,
    HEADING_FULL_LINE_RE,
    HEADING_STRIP_RE,
    NO_MATCH_ANSWER,
    SENTENCE_RE,
    WHITESPACE_RE,
    VerityRAGEngine,
    _stem,
    tenant_multi_file_where,
    tokenize_content,
)

ACRONYM_DEF_RE = re.compile(r"\b([A-Z][A-Za-z0-9/-]{1,28})\s*\(([A-Z]{2,8})\)")
PAREN_DEF_RE = re.compile(r"\b([A-Z]{2,8})\s*\(([A-Za-z][A-Za-z\s-]{4,45})\)")
TERM_IS_RE = re.compile(
    r"(?:^|[.!?]\s+)(?:A|An|The)?\s*([A-Z][a-zA-Z0-9\s-]{2,34}?)\s+"
    r"(?:is defined as|refers to|means|stands for|is a|is an|is the)\s+([^.!?]{15,150}[.!?])"
)
QUESTION_LINE_RE = re.compile(
    r"^(?:Q\.?\s*\d+[:.)]\s*|\d+[:.)]\s+|[-*•]\s*)?"
    r"((?:What|Why|How|Explain|Define|Describe|Compare|Differentiate|State|List|Derive|Discuss|When|Where|Write)\b[^\n]{10,240})$",
    re.IGNORECASE,
)


def _estimate_readability_score(text: str) -> float:
    """Compute bounded 0-100 Flesch-like plain-language simplicity score."""
    clean = CITATION_TAG_RE.sub("", text or "").strip()
    sentences = [s for s in SENTENCE_RE.split(clean) if s.strip()]
    words = re.findall(r"[a-zA-Z]+", clean)
    if not words:
        return 100.0
    syllables = 0
    for w in words:
        vowel_groups = re.findall(r"[aeiouy]+", w.lower())
        cnt = len(vowel_groups)
        if w.lower().endswith("e") and cnt > 1:
            cnt -= 1
        syllables += max(1, cnt)
    asl = len(words) / max(1, len(sentences))
    asw = syllables / len(words)
    flesch = 206.835 - (1.015 * asl) - (84.6 * asw)
    return round(max(0.0, min(100.0, flesch)), 1)


def answer_multi_file(
    rag: VerityRAGEngine,
    user_id: str,
    file_ids: list[str],
    question: str,
    history: list[dict[str, str]],
) -> dict[str, Any]:
    """FR12: Grounded RAG search across multiple files owned by the same learner."""
    t0 = time.perf_counter()
    sorted_ids = sorted(set(file_ids))
    effective_query = rag.contextualize_question(question, history)
    cache_key = f"{user_id}:multi:{','.join(sorted_ids)}:{effective_query.lower().strip()}"
    cached = rag.cache.get(cache_key)
    if cached is not None:
        rag.telemetry.record_query(
            (time.perf_counter() - t0) * 1000.0,
            cache_hit=True,
            no_match=(cached["status"] == "no_match"),
        )
        return cached

    matched = rag.hybrid_retrieve_and_rerank(
        effective_query=effective_query,
        where_clause=tenant_multi_file_where(user_id, sorted_ids),
        top_k=min(8, rag.settings.top_k + 2),
    )
    if not matched:
        res = {"status": "no_match", "answer": NO_MATCH_ANSWER, "citations": []}
        rag.cache.set(cache_key, res)
        rag.telemetry.record_query((time.perf_counter() - t0) * 1000.0, no_match=True)
        return res

    status, answer = rag.synthesize_grounded_answer(effective_query, matched, multi_file=True)
    if status == "no_match":
        res = {"status": "no_match", "answer": NO_MATCH_ANSWER, "citations": []}
        rag.cache.set(cache_key, res)
        rag.telemetry.record_query((time.perf_counter() - t0) * 1000.0, no_match=True)
        return res

    citations = [
        {
            "fileId": c["fileId"],
            "fileName": c["fileName"] or "Course Material",
            "page": c["page"],
            "quote": WHITESPACE_RE.sub(" ", HEADING_STRIP_RE.sub("", c["text"])).strip()[:220],
            "score": c["score"],
        }
        for c in matched[:4]
    ]
    res = {"status": "ok", "answer": answer, "citations": citations}
    rag.cache.set(cache_key, res)
    rag.telemetry.record_query((time.perf_counter() - t0) * 1000.0, no_match=False)
    return res


def stream_answer_events(
    rag: VerityRAGEngine,
    user_id: str,
    file_id: str,
    file_name: str,
    question: str,
    history: list[dict[str, str]],
) -> Iterator[str]:
    """Yield SSE frames ('citation', 'token', 'done') with pre-LLM similarity gating."""
    result = rag.answer_question(user_id, file_id, file_name, question, history)
    if result["status"] == "no_match":
        yield f"event: done\ndata: {json.dumps(result)}\n\n"
        return

    yield f"event: citations\ndata: {json.dumps({'citations': result['citations']})}\n\n"
    words = result["answer"].split(" ")
    step = 4
    for idx in range(0, len(words), step):
        piece = " ".join(words[idx : idx + step])
        if idx + step < len(words):
            piece += " "
        yield f"event: token\ndata: {json.dumps({'delta': piece})}\n\n"
    yield f"event: done\ndata: {json.dumps(result)}\n\n"


def generate_quiz(
    rag: VerityRAGEngine,
    user_id: str,
    file_id: str,
    topic_name: str,
    start_page: int,
    end_page: int,
    count: int = 5,
) -> dict[str, Any]:
    """Generate grounded 4-option MCQs with explanations and sourcePage citations."""
    rag.telemetry.record_feature("quiz")
    cache_key = f"{user_id}:quiz:{file_id}:{topic_name}:{start_page}:{end_page}:{count}"
    cached = rag.cache.get(cache_key)
    if cached is not None:
        return cached

    ordered = rag.get_scoped_chunks(user_id, file_id, start_page, end_page, fallback_topic=topic_name)
    if not ordered:
        return {"questions": []}

    if rag.llm_client:
        passages = "\n\n".join(f"[Page {int(m.get('page', start_page))}]\n{d}" for d, m in ordered[:8])
        sys_prompt = (
            "You are Verity, an academic quiz generator. Use ONLY the supplied passages. "
            'Return strict JSON with key "questions": array of objects each having '
            '"question", "options" (array of exactly 4 strings), "correctIndex" (0-3), '
            '"explanation" (1-2 simple sentences citing [p.N]), "difficulty" ("easy"|"medium"|"hard"), '
            'and "sourcePage" (integer page from the passage).'
        )
        usr_prompt = f"Generate {count} MCQs for topic '{topic_name}'.\n\nPassages:\n{passages}"
        raw_json = rag.llm_chat(sys_prompt, usr_prompt, json_mode=True)
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                valid_pages = {int(m.get("page", start_page)) for _, m in ordered}
                out_qs = []
                for q in (parsed.get("questions") or [])[:count]:
                    opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
                    c_idx = int(q.get("correctIndex") or 0)
                    sp = int(q.get("sourcePage") or start_page)
                    if sp not in valid_pages:
                        sp = min(valid_pages, key=lambda vp: abs(vp - sp))
                    diff = str(q.get("difficulty") or "medium").lower()
                    if diff not in ("easy", "medium", "hard"):
                        diff = "medium"
                    if len(opts) == 4 and 0 <= c_idx < 4 and q.get("question"):
                        out_qs.append(
                            {
                                "question": str(q["question"]).strip()[:260],
                                "options": opts,
                                "correctIndex": c_idx,
                                "explanation": str(q.get("explanation") or f"Supported on [p.{sp}].").strip()[:320],
                                "difficulty": diff,
                                "sourcePage": sp,
                            }
                        )
                if out_qs:
                    res = {"questions": out_qs}
                    rag.cache.set(cache_key, res)
                    return res
            except Exception:
                pass

    # Deterministic grounded MCQ builder using real statements + sibling-chunk distractors
    fact_pool: list[tuple[int, str, str]] = []
    for doc, meta in ordered:
        p_num = int(meta.get("page", start_page))
        heading = str(meta.get("heading") or "").strip() or topic_name
        clean = HEADING_FULL_LINE_RE.sub("", doc)
        for line in clean.split("\n"):
            ln = BULLET_STRIP_RE.sub("", line.strip())
            if not ln or ln.startswith("|"):
                continue
            for sent in SENTENCE_RE.split(ln):
                s = sent.strip()
                if 32 <= len(s) <= 190:
                    fact_pool.append((p_num, heading, s))

    if not fact_pool:
        first_p = int(ordered[0][1].get("page", start_page))
        excerpt = WHITESPACE_RE.sub(" ", HEADING_STRIP_RE.sub("", ordered[0][0])).strip()[:150]
        fact_pool.append((first_p, topic_name, excerpt or f"Core principles of {topic_name}."))

    generic_distractors = [
        "It ignores ordering constraints and executes every operation in exponential O(2^n) time.",
        "It relies exclusively on unverified external internet guesswork without source pages.",
        "It permanently discards all elements immediately upon insertion without retrieval.",
        "It requires manual hardware interrupts before any element can be read in memory.",
    ]

    questions: list[dict[str, Any]] = []
    difficulties = ["easy", "medium", "hard"]
    for idx, (page_num, heading, correct_stmt) in enumerate(fact_pool[:count]):
        sibling_distractors = [
            f"Only applies to unrelated external material rather than {h} ({s[:70].rstrip('.')}...)."
            for p2, h, s in fact_pool
            if s != correct_stmt and h.lower() != heading.lower()
        ]
        distractors: list[str] = []
        for cand in sibling_distractors + generic_distractors:
            if cand not in distractors and cand != correct_stmt:
                distractors.append(cand[:180])
            if len(distractors) == 3:
                break

        correct_idx = idx % 4
        options = list(distractors[:3])
        options.insert(correct_idx, correct_stmt[:180])

        questions.append(
            {
                "question": f"According to your notes on {heading} (p.{page_num}), which statement is accurate?",
                "options": options,
                "correctIndex": correct_idx,
                "explanation": f"Your uploaded material states: \"{correct_stmt[:180]}\" [p.{page_num}].",
                "difficulty": difficulties[min(2, idx % 3)],
                "sourcePage": page_num,
            }
        )

    res = {"questions": questions}
    rag.cache.set(cache_key, res)
    return res


def extract_glossary(ordered_chunks: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    glossary: list[dict[str, Any]] = []
    seen_terms: set[str] = set()

    for doc, meta in ordered_chunks:
        page_num = int(meta.get("page", 1))
        clean = WHITESPACE_RE.sub(" ", HEADING_FULL_LINE_RE.sub("", doc)).strip()

        for full_name, acronym in ACRONYM_DEF_RE.findall(clean):
            key = acronym.lower()
            if key not in seen_terms:
                seen_terms.add(key)
                glossary.append({"term": acronym, "definition": full_name.strip(), "sourcePage": page_num})

        for acronym, full_name in PAREN_DEF_RE.findall(clean):
            key = acronym.lower()
            if key not in seen_terms:
                seen_terms.add(key)
                glossary.append({"term": acronym, "definition": full_name.strip(), "sourcePage": page_num})

        for term, definition in TERM_IS_RE.findall(clean):
            t_clean = term.strip()
            key = t_clean.lower()
            if key not in seen_terms and len(t_clean.split()) <= 4:
                seen_terms.add(key)
                glossary.append(
                    {
                        "term": t_clean,
                        "definition": definition.strip()[:160],
                        "sourcePage": page_num,
                    }
                )
        if len(glossary) >= 10:
            break

    return glossary[:10]


def summarize_material(
    rag: VerityRAGEngine,
    user_id: str,
    file_id: str,
    topic_name: Optional[str] = None,
    start_page: Optional[int] = None,
    end_page: Optional[int] = None,
) -> dict[str, Any]:
    """Generate a grounded revision summary, key takeaways, glossary, and study-time estimate."""
    rag.telemetry.record_feature("summary")
    cache_key = f"{user_id}:summary:{file_id}:{topic_name or 'all'}:{start_page}:{end_page}"
    cached = rag.cache.get(cache_key)
    if cached is not None:
        return cached

    ordered = rag.get_scoped_chunks(user_id, file_id, start_page, end_page, fallback_topic=topic_name)
    if not ordered:
        return {
            "title": topic_name or "Study Summary",
            "summary": NO_MATCH_ANSWER,
            "keyTakeaways": [],
            "glossary": [],
            "studyStats": {"wordCount": 0, "estimatedReadMinutes": 0, "pageSpan": "0"},
        }

    pages_covered = sorted({int(m.get("page", 1)) for _, m in ordered})
    total_words = sum(len(d.split()) for d, _ in ordered)
    read_mins = max(1, round(total_words / 180))
    page_span = f"{pages_covered[0]}-{pages_covered[-1]}" if len(pages_covered) > 1 else str(pages_covered[0])
    glossary = extract_glossary(ordered)

    if rag.llm_client:
        passages = "\n\n".join(f"[Page {int(m.get('page', 1))}]\n{d}" for d, m in ordered[:10])
        sys_prompt = (
            "You are Verity. Summarize ONLY using the supplied passages in simple plain language. "
            'Return strict JSON with keys: "summary" (3-5 short sentences citing [p.N]) and '
            '"keyTakeaways" (array of 3-6 objects with "point" and integer "page").'
        )
        usr_prompt = f"Topic: {topic_name or 'Full Material'}\n\nPassages:\n{passages}"
        raw_json = rag.llm_chat(sys_prompt, usr_prompt, json_mode=True)
        if raw_json:
            try:
                parsed = json.loads(raw_json)
                takeaways = [
                    {"point": str(t.get("point") or "").strip()[:220], "page": int(t.get("page") or pages_covered[0])}
                    for t in (parsed.get("keyTakeaways") or [])[:6]
                    if str(t.get("point") or "").strip()
                ]
                summary_txt = str(parsed.get("summary") or "").strip()
                if summary_txt:
                    res = {
                        "title": topic_name or "Revision Cheat-Sheet",
                        "summary": summary_txt,
                        "keyTakeaways": takeaways,
                        "glossary": glossary,
                        "studyStats": {
                            "wordCount": total_words,
                            "estimatedReadMinutes": read_mins,
                            "pageSpan": page_span,
                        },
                    }
                    rag.cache.set(cache_key, res)
                    return res
            except Exception:
                pass

    takeaways: list[dict[str, Any]] = []
    summary_parts: list[str] = []
    seen_pts: set[str] = set()

    for doc, meta in ordered:
        p_num = int(meta.get("page", 1))
        clean = HEADING_FULL_LINE_RE.sub("", doc)
        for ln in clean.split("\n"):
            s = BULLET_STRIP_RE.sub("", ln.strip())
            if len(s) < 30 or s.startswith("|"):
                continue
            first_sent = SENTENCE_RE.split(s)[0].strip()
            sig = first_sent[:55].lower()
            if sig in seen_pts or len(first_sent) < 25:
                continue
            seen_pts.add(sig)
            if len(summary_parts) < 3:
                summary_parts.append(f"{first_sent.rstrip('.')} [p.{p_num}].")
            takeaways.append({"point": first_sent[:220], "page": p_num})
            if len(takeaways) >= 6:
                break
        if len(takeaways) >= 6:
            break

    res = {
        "title": topic_name or "Revision Cheat-Sheet",
        "summary": " ".join(summary_parts) if summary_parts else f"Key notes span pages {page_span}.",
        "keyTakeaways": takeaways,
        "glossary": glossary,
        "studyStats": {
            "wordCount": total_words,
            "estimatedReadMinutes": read_mins,
            "pageSpan": page_span,
        },
    }
    rag.cache.set(cache_key, res)
    return res


def solve_question_bank(
    rag: VerityRAGEngine,
    user_id: str,
    question_file_id: str,
    support_file_ids: list[str],
    markdown: Optional[str] = None,
    max_questions: int = 10,
) -> dict[str, Any]:
    """
    Section 7.5 & Section 16: Extract questions from an uploaded question bank and answer each
    strictly using learner-owned supporting material (textbooks/notes). Unanswerable questions
    are labeled 'unanswered_in_material' rather than guessed.
    """
    pages = (
        parse_page_anchored_markdown(markdown)
        if markdown
        else rag.reconstruct_pages_from_chroma(user_id, question_file_id)
    )

    extracted: list[tuple[int, str]] = []
    seen_q: set[str] = set()
    for p in pages:
        for raw_ln in p.text.split("\n"):
            ln = raw_ln.strip()
            if not ln or ln.startswith("#"):
                continue
            q_candidate: Optional[str] = None
            if ln.endswith("?") and 12 <= len(ln) <= 240:
                q_candidate = re.sub(r"^(?:Q\.?\s*\d+[:.)]\s*|\d+[:.)]\s+|[-*•]\s*)", "", ln).strip()
            else:
                m = QUESTION_LINE_RE.match(ln)
                if m:
                    q_candidate = m.group(1).strip()
            if q_candidate:
                sig = q_candidate.lower()
                if sig not in seen_q:
                    seen_q.add(sig)
                    extracted.append((p.page, q_candidate))
            if len(extracted) >= max_questions:
                break
        if len(extracted) >= max_questions:
            break

    target_files = sorted(set(support_file_ids)) if support_file_ids else [question_file_id]
    items: list[dict[str, Any]] = []
    answered_count = 0

    for source_page, q_text in extracted:
        ans = answer_multi_file(rag, user_id=user_id, file_ids=target_files, question=q_text, history=[])
        # Avoid self-echo when questionFileId is the sole source and quote is just the question itself
        valid_cites = [
            c
            for c in ans["citations"]
            if len(tokenize_content(c["quote"])) > len(tokenize_content(q_text)) + 2
            or c.get("fileId") != question_file_id
        ]
        if ans["status"] == "ok" and valid_cites:
            answered_count += 1
            items.append(
                {
                    "question": q_text,
                    "questionPage": source_page,
                    "status": "answered",
                    "answer": ans["answer"],
                    "citations": valid_cites,
                }
            )
        else:
            items.append(
                {
                    "question": q_text,
                    "questionPage": source_page,
                    "status": "unanswered_in_material",
                    "answer": "Supporting answer not found in your uploaded study files. Upload lecture notes or a textbook for this subject to ground this question.",
                    "citations": [],
                }
            )

    return {
        "totalExtracted": len(items),
        "answeredCount": answered_count,
        "unansweredCount": len(items) - answered_count,
        "items": items,
    }


def evaluate_rag(
    rag: VerityRAGEngine,
    user_id: str,
    file_id: str,
    file_name: str,
    cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Section 15: Automated 6-metric RAG benchmark (Hit Rate, Citation, Groundedness, Refusal, Simplicity, Latency)."""
    case_results: list[dict[str, Any]] = []
    in_scope_total = 0
    retrieval_hits = 0
    citation_hits = 0
    grounded_scores: list[float] = []
    simplicity_scores: list[float] = []
    out_scope_total = 0
    out_scope_refusals = 0
    latencies: list[float] = []

    for c in cases:
        q = c["question"]
        should_match = bool(c.get("shouldMatch", True))
        expected_page = c.get("expectedPage")

        t0 = time.perf_counter()
        # Bypass answer cache so latency & live pipeline are genuinely measured
        matched = rag.hybrid_retrieve_and_rerank(
            effective_query=q,
            where_clause={"$and": [{"userId": user_id}, {"fileId": file_id}]},
            top_k=rag.settings.top_k,
        )
        status, answer = rag.synthesize_grounded_answer(q, matched, multi_file=False)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(elapsed_ms)

        retrieved_pages = [m["page"] for m in matched]
        cited_pages = [int(p) for p in re.findall(r"\[p\.(\d+)\]", answer)]

        if should_match:
            in_scope_total += 1
            hit = (expected_page in retrieved_pages) if expected_page else (status == "ok")
            cite_ok = (
                (expected_page in cited_pages and expected_page in retrieved_pages)
                if expected_page
                else (status == "ok" and bool(cited_pages) and set(cited_pages).issubset(set(retrieved_pages)))
            )
            if hit:
                retrieval_hits += 1
            if cite_ok:
                citation_hits += 1

            ans_stems = {_stem(t) for t in tokenize_content(CITATION_TAG_RE.sub("", answer))}
            ctx_stems = {_stem(t) for m in matched for t in tokenize_content(m["text"])}
            grounded = (len(ans_stems & ctx_stems) / len(ans_stems)) if (status == "ok" and ans_stems) else 0.0
            grounded_scores.append(round(grounded, 3))
            if status == "ok":
                simplicity_scores.append(_estimate_readability_score(answer))

            case_results.append(
                {
                    "question": q,
                    "expectedMatch": True,
                    "actualStatus": status,
                    "retrievalHit": hit,
                    "citationAccurate": cite_ok,
                    "groundedness": round(grounded, 3),
                    "latencyMs": elapsed_ms,
                }
            )
        else:
            out_scope_total += 1
            refused = status == "no_match"
            if refused:
                out_scope_refusals += 1
            case_results.append(
                {
                    "question": q,
                    "expectedMatch": False,
                    "actualStatus": status,
                    "correctlyRefused": refused,
                    "latencyMs": elapsed_ms,
                }
            )

    sorted_lat = sorted(latencies)
    p95_lat = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0

    return {
        "fileId": file_id,
        "fileName": file_name,
        "metrics": {
            "retrievalHitRate": round(retrieval_hits / in_scope_total, 3) if in_scope_total else 1.0,
            "citationAccuracy": round(citation_hits / in_scope_total, 3) if in_scope_total else 1.0,
            "groundednessScore": round(sum(grounded_scores) / len(grounded_scores), 3) if grounded_scores else 1.0,
            "notFoundAccuracy": round(out_scope_refusals / out_scope_total, 3) if out_scope_total else 1.0,
            "simplicityScore": round(sum(simplicity_scores) / len(simplicity_scores), 1) if simplicity_scores else 80.0,
            "avgLatencyMs": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p95LatencyMs": p95_lat,
        },
        "cases": case_results,
    }
