import hashlib
import json
import math
import re
import time
from collections import OrderedDict
from functools import lru_cache
from threading import RLock
from typing import Any, Optional

import chromadb
import mmh3
import numpy as np
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.config import Settings as ChromaSettings
from openai import OpenAI

from app.cache import RuntimeTelemetry, TTLCache
from app.config import Settings
from app.markdown_converter import PageBlock, chunk_markdown, parse_page_anchored_markdown

NO_MATCH_ANSWER = "I could not find this in your uploaded material."

WORD_RE = re.compile(r"[a-zA-Z0-9]+")
HEADING_STRIP_RE = re.compile(r"(?m)^#{1,4}\s+")
HEADING_FULL_LINE_RE = re.compile(r"(?m)^#{1,4}\s+.*$")
BULLET_STRIP_RE = re.compile(r"(?m)^[-*•]\s+")
WHITESPACE_RE = re.compile(r"\s+")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
CITATION_TAG_RE = re.compile(r"\[(?:[^\[\]]*,\s*)?p\.\d+\]")

STOPWORDS = frozenset({
    "the", "is", "are", "was", "were", "be", "been", "being", "a", "an", "and", "or",
    "but", "if", "then", "else", "when", "where", "at", "by", "for", "with", "about",
    "against", "between", "into", "through", "during", "before", "after", "above",
    "below", "to", "from", "up", "down", "in", "out", "on", "off", "over", "under",
    "what", "why", "how", "which", "who", "whom", "whose", "this", "that", "these",
    "those", "explain", "describe", "define", "discuss", "tell", "give", "show", "me",
    "does", "do", "did", "can", "could", "would", "should", "will", "shall", "may",
    "might", "must", "of", "it", "its", "they", "them", "their", "there", "here",
    "have", "has", "had", "not", "no", "yes", "also", "very", "just", "more", "most",
    "some", "any", "each", "every", "such", "than", "too", "only", "same", "so",
})

FOLLOWUP_HINTS = frozenset({"it", "its", "that", "this", "those", "these", "they", "them", "more", "example", "examples"})


@lru_cache(maxsize=8192)
def _stem(word: str) -> str:
    w = word.lower()
    for suffix in ("ingly", "edly", "ment", "tion", "sion", "ness", "able", "ible", "ing", "ies", "es", "ed", "ly", "s"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            return (w[:-3] + "y") if suffix == "ies" else w[: -len(suffix)]
    return w


def tokenize_content(text: str) -> list[str]:
    return [w for w in WORD_RE.findall((text or "").lower()) if len(w) >= 3 and w not in STOPWORDS]


@lru_cache(maxsize=4096)
def _cached_local_vector(text: str, dim: int) -> list[float]:
    vec = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_content(text)
    if not tokens:
        vec[0] = 1.0
        return vec.tolist()

    tf: dict[str, int] = {}
    for tok in tokens:
        tf[tok] = tf.get(tok, 0) + 1

    for tok, count in tf.items():
        sublinear = 1.0 + math.log(count)
        h_w = mmh3.hash(f"w:{tok}", signed=True)
        vec[abs(h_w) % dim] += (1.0 if h_w >= 0 else -1.0) * (2.6 * sublinear)

        stemmed = _stem(tok)
        if stemmed != tok:
            h_s = mmh3.hash(f"s:{stemmed}", signed=True)
            vec[abs(h_s) % dim] += (1.0 if h_s >= 0 else -1.0) * (2.1 * sublinear)

        if len(tok) >= 5:
            for i in range(len(tok) - 3):
                h_c = mmh3.hash(f"c:{tok[i:i+4]}", signed=True)
                vec[abs(h_c) % dim] += (1.0 if h_c >= 0 else -1.0) * 0.22

    for i in range(len(tokens) - 1):
        h_b = mmh3.hash(f"b:{_stem(tokens[i])}_{_stem(tokens[i+1])}", signed=True)
        vec[abs(h_b) % dim] += (1.0 if h_b >= 0 else -1.0) * 1.35

    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    else:
        vec[0] = 1.0
    return np.round(vec, 6).tolist()


class LocalSemanticEmbeddingFunction(EmbeddingFunction[Documents]):
    """Vectorized C-MurmurHash3 + NumPy 384-d L2-normalized embedding function with LRU caching."""

    def __init__(self, dim: int = 384):
        self.dim = dim

    @staticmethod
    def name() -> str:
        return "verity_local_semantic_v1"

    def get_config(self) -> dict[str, Any]:
        return {"dim": self.dim}

    @classmethod
    def build_from_config(cls, config: dict[str, Any]) -> "LocalSemanticEmbeddingFunction":
        return cls(dim=int(config.get("dim", 384)))

    def __call__(self, input: Documents) -> Embeddings:
        return [_cached_local_vector(doc, self.dim) for doc in input]


class OpenAICompatEmbeddingFunction(EmbeddingFunction[Documents]):
    def __init__(self, api_key: str, model: str, base_url: Optional[str] = None):
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=25.0)
        self.model = model

    @staticmethod
    def name() -> str:
        return "verity_openai_embedding_v1"

    def get_config(self) -> dict[str, Any]:
        return {"model": self.model}

    def __call__(self, input: Documents) -> Embeddings:
        resp = self.client.embeddings.create(model=self.model, input=list(input))
        return [item.embedding for item in resp.data]


def tenant_where(user_id: str, file_id: str, *extra_clauses: dict[str, Any]) -> dict[str, Any]:
    """Rule #6 & #10: Mandatory compound tenant + file filter on every ChromaDB operation."""
    return {"$and": [{"userId": user_id}, {"fileId": file_id}, *extra_clauses]}


def tenant_multi_file_where(user_id: str, file_ids: list[str]) -> dict[str, Any]:
    """Rule #6: Compound tenant filter across multiple learner-owned files."""
    if len(file_ids) == 1:
        return tenant_where(user_id, file_ids[0])
    return {"$and": [{"userId": user_id}, {"fileId": {"$in": file_ids}}]}


class VerityRAGEngine:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.chroma_client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.embedding_fn = self._build_embedding_fn()
        collection_name = f"{settings.chroma_collection}_{settings.embedding_provider}"
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self.llm_client, self.llm_model = self._build_llm_client()
        self.cache = TTLCache(maxsize=512, ttl_seconds=600.0)
        self.telemetry = RuntimeTelemetry()
        self._locks_guard = RLock()
        self._file_locks: OrderedDict[str, RLock] = OrderedDict()

    def _get_file_lock(self, user_id: str, file_id: str) -> RLock:
        key = f"{user_id}:{file_id}"
        with self._locks_guard:
            lk = self._file_locks.get(key)
            if lk is None:
                lk = RLock()
                self._file_locks[key] = lk
                while len(self._file_locks) > 512:
                    self._file_locks.popitem(last=False)
            else:
                self._file_locks.move_to_end(key)
            return lk

    def _build_embedding_fn(self) -> EmbeddingFunction[Documents]:
        if self.settings.embedding_provider == "openai" and self.settings.has_valid_openai_key:
            return OpenAICompatEmbeddingFunction(
                api_key=self.settings.openai_api_key or "",
                model=self.settings.openai_embedding_model,
                base_url=self.settings.openai_base_url,
            )
        if self.settings.embedding_provider == "onnx":
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            return DefaultEmbeddingFunction()
        return LocalSemanticEmbeddingFunction(dim=384)

    def _build_llm_client(self) -> tuple[Optional[OpenAI], Optional[str]]:
        mode = self.settings.llm_provider
        if mode == "extractive":
            return None, None
        if mode in ("openai", "auto") and self.settings.has_valid_openai_key:
            return (
                OpenAI(
                    api_key=self.settings.openai_api_key,
                    base_url=self.settings.openai_base_url,
                    timeout=25.0,
                ),
                self.settings.openai_model,
            )
        if mode in ("ollama", "auto") and self.settings.ollama_base_url:
            base = self.settings.ollama_base_url.rstrip("/")
            if not base.endswith("/v1"):
                base = f"{base}/v1"
            return OpenAI(api_key="ollama", base_url=base, timeout=30.0), self.settings.ollama_model
        return None, None

    def llm_chat(self, system_prompt: str, user_prompt: str, json_mode: bool = False) -> Optional[str]:
        if not self.llm_client or not self.llm_model:
            return None
        try:
            kwargs: dict[str, Any] = {
                "model": self.llm_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.1,
                "max_tokens": 950,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}
            resp = self.llm_client.chat.completions.create(**kwargs)
            return (resp.choices[0].message.content or "").strip()
        except Exception:
            return None

    def get_metrics_snapshot(self) -> dict[str, Any]:
        try:
            vec_count = self.collection.count()
        except Exception:
            vec_count = 0
        return self.telemetry.snapshot(cache_entries=self.cache.size(), vector_count=vec_count)

    def delete_file_vectors(self, user_id: str, file_id: str) -> dict[str, Any]:
        with self._get_file_lock(user_id, file_id):
            self.cache.invalidate_file(user_id, file_id)
            where = tenant_where(user_id, file_id)
            existing = self.collection.get(where=where, include=[])
            ids = existing.get("ids") or []
            if ids:
                self.collection.delete(ids=ids)
            return {"status": "deleted", "fileId": file_id, "deletedCount": len(ids)}

    def ingest_document(self, user_id: str, file_id: str, file_name: str, markdown: str) -> dict[str, Any]:
        with self._get_file_lock(user_id, file_id):
            self.delete_file_vectors(user_id, file_id)
            pages, chunks = chunk_markdown(markdown, chunk_size=750, overlap=120)
            if not chunks:
                self.telemetry.record_ingest()
                return {"status": "ok", "chunksCount": 0, "pageCount": max(1, len(pages))}

            batch_size = 128
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start : start + batch_size]
                self.collection.upsert(
                    ids=[f"{file_id}_{c.chunk_index}" for c in batch],
                    documents=[c.text for c in batch],
                    metadatas=[
                        {
                            "userId": user_id,
                            "fileId": file_id,
                            "fileName": file_name,
                            "page": int(c.page),
                            "chunkIndex": int(c.chunk_index),
                            "heading": c.heading or "",
                        }
                        for c in batch
                    ],
                )
            self.telemetry.record_ingest()
            return {"status": "ok", "chunksCount": len(chunks), "pageCount": max(1, len(pages))}

    def reconstruct_pages_from_chroma(self, user_id: str, file_id: str) -> list[PageBlock]:
        res = self.collection.get(
            where=tenant_where(user_id, file_id),
            include=["documents", "metadatas"],
        )
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []
        paired = sorted(
            zip(docs, metas),
            key=lambda item: (int(item[1].get("page", 1)), int(item[1].get("chunkIndex", 0))),
        )
        by_page: dict[int, list[str]] = {}
        headings_by_page: dict[int, list[str]] = {}
        for doc, meta in paired:
            p = int(meta.get("page", 1))
            by_page.setdefault(p, []).append(doc)
            h = str(meta.get("heading") or "").strip()
            if h and h not in headings_by_page.setdefault(p, []):
                headings_by_page[p].append(h)

        return [
            PageBlock(page=p, text="\n\n".join(texts), headings=headings_by_page.get(p, []))
            for p, texts in sorted(by_page.items())
        ]

    def get_scoped_chunks(
        self,
        user_id: str,
        file_id: str,
        start_page: Optional[int] = None,
        end_page: Optional[int] = None,
        fallback_topic: Optional[str] = None,
    ) -> list[tuple[str, dict[str, Any]]]:
        clauses: list[dict[str, Any]] = []
        if start_page is not None:
            clauses.append({"page": {"$gte": int(start_page)}})
        if end_page is not None:
            clauses.append({"page": {"$lte": int(end_page)}})

        res = self.collection.get(
            where=tenant_where(user_id, file_id, *clauses),
            include=["documents", "metadatas"],
        )
        docs = res.get("documents") or []
        metas = res.get("metadatas") or []

        if not docs and fallback_topic:
            q_res = self.collection.query(
                query_texts=[fallback_topic],
                n_results=min(6, self.settings.top_k + 1),
                where=tenant_where(user_id, file_id),
                include=["documents", "metadatas"],
            )
            docs = (q_res.get("documents") or [[]])[0]
            metas = (q_res.get("metadatas") or [[]])[0]

        return sorted(
            zip(docs, metas),
            key=lambda item: (int(item[1].get("page", 1)), int(item[1].get("chunkIndex", 0))),
        )

    def analyze_document(
        self,
        user_id: str,
        file_id: str,
        original_name: str,
        markdown: Optional[str] = None,
    ) -> dict[str, Any]:
        cache_key = f"{user_id}:analyze:{file_id}:{hashlib.md5((markdown or '').encode('utf-8')).hexdigest()[:10]}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        pages = (
            parse_page_anchored_markdown(markdown)
            if markdown
            else self.reconstruct_pages_from_chroma(user_id, file_id)
        )
        total_pages = max(1, pages[-1].page if pages else 1)

        clean_title = re.sub(r"\.[^.]+$", "", original_name or "Course Material")
        clean_title = re.sub(r"[_-]+", " ", clean_title).strip() or "Course Material"

        heading_entries: list[dict[str, Any]] = []
        seen_lower: set[str] = set()
        for p in pages:
            for h in p.headings:
                norm_h = re.sub(r"^(?:#+\s*)", "", h).strip()
                if 3 <= len(norm_h) <= 95 and norm_h.lower() not in seen_lower:
                    seen_lower.add(norm_h.lower())
                    heading_entries.append({"name": norm_h, "page": p.page})

        if self.llm_client and pages:
            sample_excerpts = "\n\n".join(
                f"[Page {p.page}] {p.text[:450]}" for p in (pages[:3] + pages[-2:] if len(pages) > 5 else pages)
            )
            headings_summary = "\n".join(f"- p.{e['page']}: {e['name']}" for e in heading_entries[:20])
            sys_prompt = (
                "You analyze uploaded academic study material and reply ONLY in valid JSON with keys: "
                '"subject" (short string), "purpose" (1-2 simple sentences), and "topics" '
                '(array of 2 to 8 objects with "name", "startPage", "endPage").'
            )
            usr_prompt = (
                f"File name: {original_name}\nTotal pages: {total_pages}\n"
                f"Detected headings:\n{headings_summary or 'None'}\n\nSample text:\n{sample_excerpts}"
            )
            raw_json = self.llm_chat(sys_prompt, usr_prompt, json_mode=True)
            if raw_json:
                try:
                    parsed = json.loads(raw_json)
                    valid_topics = []
                    for t in (parsed.get("topics") or [])[:8]:
                        name = str(t.get("name") or "").strip()[:140]
                        sp = max(1, min(total_pages, int(t.get("startPage") or 1)))
                        ep = max(sp, min(total_pages, int(t.get("endPage") or total_pages)))
                        if name:
                            valid_topics.append({"name": name, "startPage": sp, "endPage": ep})
                    if valid_topics:
                        result = {
                            "subject": str(parsed.get("subject") or clean_title).strip()[:100],
                            "purpose": str(parsed.get("purpose") or "").strip()[:260]
                            or f"Covers core concepts and notes from {clean_title}.",
                            "topics": valid_topics,
                        }
                        self.cache.set(cache_key, result)
                        return result
                except Exception:
                    pass

        first_heading = heading_entries[0]["name"] if heading_entries else None
        subject = first_heading if (first_heading and len(first_heading) <= 65) else clean_title

        first_body = HEADING_FULL_LINE_RE.sub("", pages[0].text if pages else "")
        first_body = WHITESPACE_RE.sub(" ", first_body).strip()
        sentences = [s.strip() for s in SENTENCE_RE.split(first_body) if len(s.strip()) > 25]
        purpose = (
            " ".join(sentences[:2])[:240]
            if sentences
            else f"Covers core concepts, definitions, and structured notes from {clean_title}."
        )

        topics: list[dict[str, Any]] = []
        if len(heading_entries) >= 2:
            capped = heading_entries[:8]
            for idx, entry in enumerate(capped):
                next_page = capped[idx + 1]["page"] if idx + 1 < len(capped) else None
                end_p = max(entry["page"], next_page - 1) if next_page else total_pages
                topics.append({"name": entry["name"], "startPage": entry["page"], "endPage": end_p})
        else:
            bucket_count = min(4, total_pages)
            span = max(1, math.ceil(total_pages / bucket_count))
            for i in range(bucket_count):
                sp = i * span + 1
                ep = min(total_pages, (i + 1) * span)
                if sp <= total_pages:
                    t_name = f"{subject} — Core Concepts" if bucket_count == 1 else f"Part {i + 1}: Pages {sp}–{ep}"
                    topics.append({"name": t_name, "startPage": sp, "endPage": ep})

        result = {"subject": subject, "purpose": purpose, "topics": topics}
        self.cache.set(cache_key, result)
        return result

    def generate_study_cards(
        self,
        user_id: str,
        file_id: str,
        topic_name: str,
        start_page: int,
        end_page: int,
    ) -> dict[str, Any]:
        self.telemetry.record_feature("cards")
        ordered = self.get_scoped_chunks(user_id, file_id, start_page, end_page, fallback_topic=topic_name)
        if not ordered:
            return {"cards": []}

        if self.llm_client:
            passages = "\n\n".join(f"[Page {int(m.get('page', start_page))}]\n{d}" for d, m in ordered[:8])
            sys_prompt = (
                "You are Verity, a study card generator. Use ONLY the supplied passages. "
                'Write simple, plain-language study cards in strict JSON with key "cards": '
                'an array of 3 to 6 objects each having "question", "answer" (1-3 short sentences), '
                '"keyPoints" (array of 2-3 short bullet strings), and "sourcePage" (integer page from passage).'
            )
            usr_prompt = f"Topic: {topic_name} (Pages {start_page}-{end_page})\n\nPassages:\n{passages}"
            raw_json = self.llm_chat(sys_prompt, usr_prompt, json_mode=True)
            if raw_json:
                try:
                    parsed = json.loads(raw_json)
                    valid_pages = {int(m.get("page", start_page)) for _, m in ordered}
                    cards = []
                    for c in (parsed.get("cards") or [])[:6]:
                        q = str(c.get("question") or "").strip()
                        a = str(c.get("answer") or "").strip()
                        kps = [str(k).strip() for k in (c.get("keyPoints") or []) if str(k).strip()][:4]
                        sp = int(c.get("sourcePage") or start_page)
                        if sp not in valid_pages:
                            sp = min(valid_pages, key=lambda vp: abs(vp - sp))
                        if q and a:
                            cards.append(
                                {
                                    "question": q[:240],
                                    "answer": a[:400],
                                    "keyPoints": kps or [f"Source page {sp}"],
                                    "sourcePage": sp,
                                }
                            )
                    if cards:
                        return {"cards": cards}
                except Exception:
                    pass

        cards = []
        seen_leads: set[str] = set()
        for doc, meta in ordered:
            page_num = int(meta.get("page", start_page))
            heading = str(meta.get("heading") or "").strip() or topic_name
            lines = [ln.strip() for ln in doc.split("\n") if ln.strip()]
            statements = [
                BULLET_STRIP_RE.sub("", ln).strip()
                for ln in lines
                if not ln.startswith("#") and not ln.startswith("| ---") and not ln.startswith("|---")
            ]
            statements = [s for s in statements if len(s) >= 30]
            if not statements:
                continue

            lead = statements[0]
            sig = lead[:60].lower()
            if sig in seen_leads:
                continue
            seen_leads.add(sig)

            key_points = [s[:117] + "..." if len(s) > 120 else s for s in statements[:3]]
            q_text = (
                f"What is the core idea of {heading}?"
                if len(cards) == 0
                else f"What key points are explained under {heading} (p.{page_num})?"
            )
            cards.append(
                {
                    "question": q_text,
                    "answer": lead[:257] + "..." if len(lead) > 260 else lead,
                    "keyPoints": key_points,
                    "sourcePage": page_num,
                }
            )
            if len(cards) >= 6:
                break

        if not cards:
            first_page = int(ordered[0][1].get("page", start_page))
            snippet = WHITESPACE_RE.sub(" ", ordered[0][0]).strip()[:240]
            cards.append(
                {
                    "question": f"What does your material cover under {topic_name}?",
                    "answer": snippet or f"Review page {first_page} for notes on {topic_name}.",
                    "keyPoints": [f"Source page {first_page}"],
                    "sourcePage": first_page,
                }
            )

        return {"cards": cards}

    @staticmethod
    def contextualize_question(question: str, history: list[dict[str, str]]) -> str:
        if not history:
            return question
        words = WORD_RE.findall(question.lower())
        content_tokens = tokenize_content(question)
        needs_context = len(content_tokens) <= 2 or (len(words) <= 6 and bool(set(words) & FOLLOWUP_HINTS))
        if not needs_context:
            return question
        for turn in reversed(history):
            if turn.get("role") == "user" and turn.get("text"):
                return f"{turn['text']} — {question}"
        return question

    def hybrid_retrieve_and_rerank(
        self,
        effective_query: str,
        where_clause: dict[str, Any],
        top_k: Optional[int] = None,
    ) -> list[dict[str, Any]]:
        """
        Hybrid RAG Retriever:
        1. Pulls wider dense pool from ChromaDB (3x top_k).
        2. Scores BM25-saturated lexical match + bigram phrase boost + heading alignment.
        3. Applies strict out-of-syllabus similarity gate (Rule #12).
        4. Re-ranks via Reciprocal Rank Fusion (RRF) + Maximal Marginal Relevance (MMR, lambda=0.75).
        """
        k = top_k or self.settings.top_k
        pool_size = min(18, max(8, k * 3))
        query_res = self.collection.query(
            query_texts=[effective_query],
            n_results=pool_size,
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )
        docs = (query_res.get("documents") or [[]])[0]
        metas = (query_res.get("metadatas") or [[]])[0]
        distances = (query_res.get("distances") or [[]])[0]

        q_tokens = tokenize_content(effective_query)
        if not q_tokens or not docs:
            return []

        q_stems = [_stem(qt) for qt in q_tokens]
        q_bigrams = {f"{q_stems[i]}_{q_stems[i+1]}" for i in range(len(q_stems) - 1)}

        candidates: list[dict[str, Any]] = []
        avg_dl = max(20.0, sum(len(tokenize_content(d)) for d in docs) / len(docs))

        for vec_rank, (doc, meta, dist) in enumerate(zip(docs, metas, distances)):
            vector_sim = max(0.0, min(1.0, 1.0 - float(dist)))
            doc_tokens_list = tokenize_content(doc)
            c_tokens = set(doc_tokens_list)
            stem_tf: dict[str, int] = {}
            for tok in doc_tokens_list:
                s = _stem(tok)
                stem_tf[s] = stem_tf.get(s, 0) + 1
            c_stems = set(stem_tf.keys())
            doc_bigrams = {
                f"{_stem(doc_tokens_list[i])}_{_stem(doc_tokens_list[i+1])}"
                for i in range(len(doc_tokens_list) - 1)
            }

            lexical_hits = 0.0
            exact_hits = 0
            bm25_raw = 0.0
            dl = max(1, len(doc_tokens_list))

            for qt, qs in zip(q_tokens, q_stems):
                tf_val = stem_tf.get(qs, 0)
                if qt in c_tokens:
                    lexical_hits += 1.0
                    exact_hits += 1
                    bm25_raw += (tf_val * 2.5) / (tf_val + 1.5 * (0.25 + 0.75 * (dl / avg_dl)))
                elif tf_val > 0 and len(qs) >= 4:
                    lexical_hits += 0.85
                    bm25_raw += (tf_val * 2.0) / (tf_val + 1.5 * (0.25 + 0.75 * (dl / avg_dl)))
                elif len(qt) >= 5 and any(
                    len(ct) >= 5 and (qt.startswith(ct[:5]) or ct.startswith(qt[:5])) for ct in c_tokens
                ):
                    lexical_hits += 0.6
                    bm25_raw += 0.45

            phrase_bonus = 0.12 * len(q_bigrams & doc_bigrams) if q_bigrams else 0.0
            heading_str = str(meta.get("heading") or "")
            heading_stems = {_stem(t) for t in tokenize_content(heading_str)}
            heading_bonus = 0.10 if (heading_stems & set(q_stems)) else 0.0

            coverage = lexical_hits / max(1, len(q_tokens))
            bm25_norm = min(1.0, (bm25_raw / max(1.0, len(q_tokens) * 1.4)) + phrase_bonus + heading_bonus)

            if self.settings.embedding_provider == "local":
                min_hits = 1.0 if len(q_tokens) == 1 else 1.25
                passes_lexical = lexical_hits >= min_hits or (exact_hits >= 1 and coverage >= 0.45)
                base_score = 0.48 * vector_sim + 0.52 * max(bm25_norm, min(1.0, coverage * 1.15))
                if not passes_lexical or base_score < self.settings.similarity_threshold:
                    continue
            else:
                base_score = 0.68 * vector_sim + 0.32 * max(bm25_norm, min(1.0, coverage * 1.15))
                passes_gate = vector_sim >= 0.52 or (vector_sim >= 0.28 and lexical_hits >= 1.0)
                if not passes_gate or base_score < self.settings.similarity_threshold:
                    continue

            candidates.append(
                {
                    "text": doc,
                    "page": int(meta.get("page", 1)),
                    "fileId": str(meta.get("fileId") or ""),
                    "fileName": str(meta.get("fileName") or ""),
                    "heading": heading_str,
                    "vec_rank": vec_rank,
                    "bm25_norm": bm25_norm,
                    "base_score": base_score,
                    "stems": c_stems,
                }
            )

        if not candidates:
            return []

        # Reciprocal Rank Fusion (RRF) between dense vector rank and BM25 lexical rank
        by_bm25 = sorted(range(len(candidates)), key=lambda idx: candidates[idx]["bm25_norm"], reverse=True)
        lex_ranks = {cand_idx: rank for rank, cand_idx in enumerate(by_bm25)}
        for idx, cand in enumerate(candidates):
            rrf = (1.0 / (60.0 + cand["vec_rank"])) + (1.0 / (60.0 + lex_ranks[idx]))
            cand["rrf_score"] = round(min(0.99, cand["base_score"] + rrf * 4.5), 3)

        # Maximal Marginal Relevance (MMR, lambda=0.75) diversification
        selected_raw: list[dict[str, Any]] = []
        remaining = list(candidates)
        lam = 0.75
        while remaining and len(selected_raw) < min(k, 5):
            best_idx = 0
            best_mmr = -1e9
            for i, cand in enumerate(remaining):
                if not selected_raw:
                    mmr_val = cand["rrf_score"]
                else:
                    max_redundancy = max(
                        len(cand["stems"] & prev["stems"]) / max(1, len(cand["stems"] | prev["stems"]))
                        for prev in selected_raw
                    )
                    mmr_val = lam * cand["rrf_score"] - (1.0 - lam) * max_redundancy
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_idx = i
            selected_raw.append(remaining.pop(best_idx))

        return [
            {
                "text": chosen["text"],
                "page": chosen["page"],
                "fileId": chosen["fileId"],
                "fileName": chosen["fileName"],
                "heading": chosen["heading"],
                "score": chosen["rrf_score"],
            }
            for chosen in selected_raw
        ]

    def synthesize_grounded_answer(
        self,
        effective_query: str,
        matched: list[dict[str, Any]],
        multi_file: bool = False,
    ) -> tuple[str, str]:
        """Returns (status, answer_text) strictly grounded in matched passages."""
        if not matched:
            return "no_match", NO_MATCH_ANSWER

        def _fmt_tag(c: dict[str, Any]) -> str:
            if multi_file and c.get("fileName"):
                return f"[{c['fileName']}, p.{c['page']}]"
            return f"[p.{c['page']}]"

        if self.llm_client:
            context_block = "\n\n".join(f"{_fmt_tag(c)} {c['text']}" for c in matched[:4])
            cite_rule = "[FileName, p.N]" if multi_file else "[p.N]"
            sys_prompt = (
                "You are Verity, a study assistant.\n"
                "Answer ONLY using the context passages below.\n"
                "If the context does not contain the answer, reply exactly:\n"
                f'  "{NO_MATCH_ANSWER}"\n'
                "Explain in simple, plain language with short sentences.\n"
                "If you must use a technical term, explain it in one short line.\n"
                f"After each claim, cite the source like this: {cite_rule}."
            )
            usr_prompt = f"Context:\n{context_block}\n\nQuestion: {effective_query}"
            llm_reply = self.llm_chat(sys_prompt, usr_prompt, json_mode=False)
            if llm_reply:
                if NO_MATCH_ANSWER.lower() in llm_reply.lower():
                    return "no_match", NO_MATCH_ANSWER
                if not CITATION_TAG_RE.search(llm_reply):
                    llm_reply = f"{llm_reply.rstrip()} {_fmt_tag(matched[0])}"
                return "ok", llm_reply

        q_stems = {_stem(t) for t in tokenize_content(effective_query)}
        candidate_sentences: list[tuple[float, dict[str, Any], str]] = []
        for rank, chunk in enumerate(matched[:3]):
            clean_body = HEADING_FULL_LINE_RE.sub("", chunk["text"])
            clean_body = BULLET_STRIP_RE.sub("", clean_body)
            clean_body = WHITESPACE_RE.sub(" ", clean_body).strip()
            for sent in SENTENCE_RE.split(clean_body):
                s = sent.strip()
                if len(s) < 18:
                    continue
                s_stems = {_stem(t) for t in tokenize_content(s)}
                overlap_cnt = len(q_stems & s_stems)
                rel = overlap_cnt * 1.5 + (chunk["score"] * 2.0) - (rank * 0.25)
                candidate_sentences.append((rel, chunk, s))

        candidate_sentences.sort(key=lambda x: x[0], reverse=True)
        picked: list[tuple[dict[str, Any], str]] = []
        seen_s: set[str] = set()
        for _, chunk, sent in candidate_sentences:
            key = sent[:50].lower()
            if key not in seen_s:
                seen_s.add(key)
                picked.append((chunk, sent))
            if len(picked) >= 2:
                break

        if not picked:
            top = matched[0]
            fallback_txt = WHITESPACE_RE.sub(" ", HEADING_STRIP_RE.sub("", top["text"])).strip()[:360]
            return "ok", f"{fallback_txt} {_fmt_tag(top)}"

        parts = [f"{s.rstrip('.')}." if not s.endswith((".", "!", "?")) else s for _, s in picked]
        tags = list(OrderedDict.fromkeys(_fmt_tag(c) for c, _ in picked))
        return "ok", f"{' '.join(parts)[:420]} {' '.join(tags)}"

    def answer_question(
        self,
        user_id: str,
        file_id: str,
        file_name: str,
        question: str,
        history: list[dict[str, str]],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        effective_query = self.contextualize_question(question, history)
        cache_key = f"{user_id}:ask:{file_id}:{effective_query.lower().strip()}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            self.telemetry.record_query((time.perf_counter() - t0) * 1000.0, cache_hit=True, no_match=(cached["status"] == "no_match"))
            return cached

        matched = self.hybrid_retrieve_and_rerank(
            effective_query=effective_query,
            where_clause=tenant_where(user_id, file_id),
            top_k=self.settings.top_k,
        )
        if not matched:
            res = {"status": "no_match", "answer": NO_MATCH_ANSWER, "citations": []}
            self.cache.set(cache_key, res)
            self.telemetry.record_query((time.perf_counter() - t0) * 1000.0, no_match=True)
            return res

        status, answer = self.synthesize_grounded_answer(effective_query, matched, multi_file=False)
        if status == "no_match":
            res = {"status": "no_match", "answer": NO_MATCH_ANSWER, "citations": []}
            self.cache.set(cache_key, res)
            self.telemetry.record_query((time.perf_counter() - t0) * 1000.0, no_match=True)
            return res

        citations = [
            {
                "fileName": c["fileName"] or file_name,
                "page": c["page"],
                "quote": WHITESPACE_RE.sub(" ", HEADING_STRIP_RE.sub("", c["text"])).strip()[:220],
                "score": c["score"],
            }
            for c in matched[:3]
        ]
        res = {"status": "ok", "answer": answer, "citations": citations}
        self.cache.set(cache_key, res)
        self.telemetry.record_query((time.perf_counter() - t0) * 1000.0, no_match=False)
        return res
