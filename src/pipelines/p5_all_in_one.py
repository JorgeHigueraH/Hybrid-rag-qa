import gc
import hashlib
import json
import re
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import torch
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from src.base import BaseQAPipeline, Prediction
from src.prompts import build_quote_grounded_messages
from src.retrieval import HybridRetriever
from src.web_search import CachedWebSearch


class QuoteGroundedExtraction(BaseModel):
    is_answerable: bool = Field(
        description=(
            "True when the question is coherent and at least one provided passage "
            "states the requested fact (including via synonyms or standard qualifiers "
            "like 'de facto'); otherwise False."
        )
    )
    source_passage_id: str = Field(
        description=(
            "Exact passage ID containing the answer (e.g., P1, P2), "
            "or NONE when is_answerable is False."
        )
    )
    verbatim_quote: str = Field(
        description=(
            "Exact contiguous substring copied character-for-character from the source "
            "passage containing the answer (NEVER use '...' ellipsis), or empty string."
        )
    )
    atomic_answer: str = Field(
        description=(
            "Shortest complete factual answer span (1 to 8 words) copied directly "
            "from the verified source passage, or UNANSWERABLE when is_answerable is False."
        )
    )


def is_corrupt_question(question: str) -> bool:
    q = question.strip()
    if not q:
        return True
    alpha_words = re.findall(r"[a-zA-Z]{2,}", q)
    if len(alpha_words) < 2:
        return True
    letters = re.findall(r"[a-zA-Z]", q)
    if not letters:
        return True
    vowels = re.findall(r"[aeiouAEIOU]", q)
    if len(vowels) / len(letters) < 0.15:
        return True
    non_standard = re.findall(r"[^a-zA-Z0-9\s\?\.,'’\"\-–—:;()]", q)
    if len(non_standard) / len(q) > 0.30:
        return True

    unquoted = re.sub(r"\"[^\"]*\"|'[^']*'|“[^”]*”|‘[^’]*’", " ", q)
    if re.search(r"\b(?:i|me|my|mine|myself)\b", unquoted, flags=re.IGNORECASE):
        return True

    words = unquoted.split()
    if len(words) <= 7:
        has_bare_pronoun = bool(
            re.search(
                r"\b(?:he|she|they|them|their|this|that|these|those)\b",
                unquoted,
                flags=re.IGNORECASE,
            )
        )
        mid_caps = re.findall(r"\b[A-Z][a-zA-Z0-9\-]{2,}\b", " ".join(words[1:]))
        if has_bare_pronoun and not mid_caps:
            return True

    return False


def has_recent_temporal_cue(question: str) -> bool:
    return bool(
        re.search(
            r"\b(?:202[1-6]|currently|current|latest|recent|recently|today|now)\b",
            question,
            flags=re.IGNORECASE,
        )
    )


def extract_query_entities(question: str) -> list[str]:
    words = question.strip().rstrip("?").split()
    if len(words) <= 1:
        return []
    body = " ".join(words[1:])
    proper = re.findall(r"\b[A-Z][a-zA-Z0-9\-]{3,}(?:\s+[A-Z][a-zA-Z0-9\-]{2,})*\b", body)
    years_or_codes = re.findall(r"\b(?:\d{4}|[A-Z]{2,}\d*)\b", body)
    entities = []
    for item in proper + years_or_codes:
        norm = normalize_span(item)
        if len(norm) >= 4 and norm not in entities:
            entities.append(norm)
    return entities


def has_entity_overlap(question: str, docs: list[dict]) -> bool:
    entities = extract_query_entities(question)
    if not entities or not docs:
        return False
    combined_text = " ".join(normalize_span(d.get("text", "")) for d in docs)
    return any(re.search(rf"\b{re.escape(ent)}\b", combined_text) for ent in entities)


def condense_web_query(question: str) -> str:
    q = str(question).strip().replace("’", "'").replace("“", '"').replace("”", '"')
    return " ".join(q.split())


def normalize_span(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = (
        text.lower()
        .replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("–", "-")
        .replace("—", "-")
        .replace("-", " ")
        .replace("˚", " ")
        .replace("°", " ")
    )
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def clean_surface_artifacts(text: str) -> str:
    text = text.strip()
    text = text.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    text = re.sub(r"^(?:math:|latex:|answer:)\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^strconv\((.*)\)$", r"\1", text, flags=re.IGNORECASE)
    text = re.sub(r"^\{\s*([^{}]+?)\s*\}$", r"\1", text)
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        text = text[1:-1].strip()
    return text.strip().rstrip(".").strip()


def refine_atomic_answer(answer: str, question: str) -> str:
    ans = answer.strip()
    if not ans or ans.upper() == "UNANSWERABLE":
        return ans

    q_lower = question.lower().strip()
    refined = re.sub(
        r"\s*\(\d+(?:[.,]\d+)?\s*(?:m|km|cm|mm|ft|in|kg|g|lb|lbs|mi)\)$",
        "",
        ans,
        flags=re.IGNORECASE,
    ).strip()

    if re.search(r"\b(?:what|which)\s+year\b|\bwhen\b", q_lower):
        refined = re.sub(
            r"^(?:after|before|around|about|circa|in|on|during)\s+(?=\d{3,4}\b)",
            "",
            refined,
            flags=re.IGNORECASE,
        ).strip()

    if re.search(r"\bsquare\s+meters?\b|\bm2\b|\bm²\b", q_lower):
        refined = re.sub(
            r"\s*(?:m2|m²|sq\.?\s*m|square\s+meters?)$",
            "",
            refined,
            flags=re.IGNORECASE,
        ).strip()

    if re.search(r"\bbetween\s+(?:what|which)\b", q_lower):
        refined = re.sub(
            r"^between\s+",
            "",
            refined,
            flags=re.IGNORECASE,
        ).strip()

    title_match = re.search(
        r"\b(?:what|which)\s+(pope|president|emperor)\b",
        q_lower,
    )
    if title_match:
        title_word = re.escape(title_match.group(1))
        refined = re.sub(
            rf"^{title_word}\s+",
            "",
            refined,
            flags=re.IGNORECASE,
        ).strip()

    return refined if refined else ans


def unigram_overlap(text_a: str, text_b: str) -> float:
    tokens_a = set(normalize_span(text_a).split())
    tokens_b = set(normalize_span(text_b).split())
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    denom = min(len(tokens_a), len(tokens_b))
    return inter / denom if denom > 0 else 0.0


class CachedCrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-large",
        cache_path: str | Path = "indexes/rerank_cache_p5.json",
        device: str | None = None,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.cache_path = Path(cache_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.cache: dict[str, float] = self._load_cache()
        self._dirty = False
        self._backend = None
        self._model = None
        self._tokenizer = None

    def _load_cache(self) -> dict[str, float]:
        if self.cache_path.exists():
            with open(self.cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def save_cache(self):
        if not self._dirty:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=2)
        self._dirty = False

    def _make_key(self, query: str, text: str) -> str:
        raw = f"{self.model_name}||{query.strip()}||{text.strip()}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _ensure_model(self):
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(
                self.model_name,
                device=self.device,
                max_length=512,
            )
            if self.device == "cuda":
                self._model.model.half()
            self._backend = "sentence_transformers"
        except Exception:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name
            ).to(self.device)
            if self.device == "cuda":
                self._model.half()
            self._model.eval()
            self._backend = "transformers"

    def unload(self):
        self.save_cache()
        self._model = None
        self._tokenizer = None
        self._backend = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def score_pairs(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []

        scores: list[float | None] = [None] * len(texts)
        missing_indices: list[int] = []
        missing_pairs: list[tuple[str, str]] = []
        keys: list[str] = []

        for idx, text in enumerate(texts):
            k = self._make_key(query, text)
            keys.append(k)
            if k in self.cache:
                scores[idx] = float(self.cache[k])
            else:
                missing_indices.append(idx)
                missing_pairs.append((query, text))

        if missing_pairs:
            self._ensure_model()
            if self._backend == "sentence_transformers":
                raw_scores = self._model.predict(
                    missing_pairs,
                    batch_size=self.batch_size,
                    show_progress_bar=False,
                )
                computed = [float(s) for s in raw_scores]
            else:
                computed = []
                for start in range(0, len(missing_pairs), self.batch_size):
                    batch = missing_pairs[start : start + self.batch_size]
                    enc = self._tokenizer(
                        [p[0] for p in batch],
                        [p[1] for p in batch],
                        padding=True,
                        truncation=True,
                        max_length=512,
                        return_tensors="pt",
                    ).to(self.device)
                    with torch.no_grad():
                        logits = self._model(**enc).logits.view(-1)
                    computed.extend(float(x) for x in logits.cpu().tolist())

            for idx, val in zip(missing_indices, computed):
                scores[idx] = val
                self.cache[keys[idx]] = val
            self._dirty = True

        return [float(s) if s is not None else -99.0 for s in scores]

    def rerank(
        self,
        query: str,
        docs: list[dict],
        top_n: int = 5,
        dedup_threshold: float = 0.75,
    ) -> list[dict]:
        if not docs:
            return []

        texts = [d["text"] for d in docs]
        scores = self.score_pairs(query, texts)

        scored_docs = []
        for doc, sc in zip(docs, scores):
            enriched = dict(doc)
            enriched["rerank_score"] = sc
            scored_docs.append(enriched)

        scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)

        selected: list[dict] = []
        for cand in scored_docs:
            if len(selected) >= top_n:
                break
            is_dup = any(
                unigram_overlap(cand["text"], prev["text"]) >= dedup_threshold
                for prev in selected
            )
            if not is_dup:
                selected.append(cand)

        return selected


class AllInOneRAGPipeline(BaseQAPipeline):
    def __init__(
        self,
        retriever: HybridRetriever,
        web_searcher: CachedWebSearch,
        reranker: CachedCrossEncoderReranker,
        model_name: str = "qwen2.5:7b",
        top_k_retrieve: int = 40,
        top_n_local: int = 5,
        top_n_web: int = 4,
        t_local_try: float = -2.0,
        t_min_evidence: float = -3.5,
        use_few_shot: bool = True,
        prompt_variant: str = "v1_default",
        enable_web_fallback_on_abstain: bool = True,
    ):
        super().__init__(name=f"p5_all_in_one_{model_name}")

        self.retriever = retriever
        self.web_searcher = web_searcher
        self.reranker = reranker
        self.model_name = model_name
        self.top_k_retrieve = top_k_retrieve
        self.top_n_local = top_n_local
        self.top_n_web = top_n_web
        self.t_local_try = t_local_try
        self.t_min_evidence = t_min_evidence
        self.use_few_shot = use_few_shot
        self.prompt_variant = prompt_variant
        self.enable_web_fallback_on_abstain = enable_web_fallback_on_abstain

        self.last_trajectory: list[dict] = []
        self.last_llm_calls: int = 0
        self.last_diagnostics: dict = {}

        llm = ChatOllama(
            model=model_name,
            temperature=0,
            num_ctx=6144,
            num_predict=256,
            reasoning=False,
            client_kwargs={"timeout": 60.0},
        )
        self.structured_llm = llm.with_structured_output(
            QuoteGroundedExtraction,
            include_raw=True,
        )

    def _lookup_corpus_doc(self, doc_id: str) -> dict | None:
        for attr in ("doc_map", "id_to_doc", "docs_by_id", "corpus_map"):
            store = getattr(self.retriever, attr, None)
            if isinstance(store, dict) and doc_id in store:
                val = store[doc_id]
                return val if isinstance(val, dict) else {"id": doc_id, "text": str(val)}
        for attr in ("docs", "corpus", "chunks", "documents"):
            seq = getattr(self.retriever, attr, None)
            if isinstance(seq, list):
                m = re.match(r"^([a-zA-Z_]+)(\d+)$", doc_id)
                if m:
                    idx = int(m.group(2))
                    if 0 <= idx < len(seq) and isinstance(seq[idx], dict) and seq[idx].get("id") == doc_id:
                        return seq[idx]
        return None

    def _enrich_with_neighbors(self, ranked_local: list[dict]) -> list[dict]:
        enriched_list: list[dict] = []
        for rank_idx, doc in enumerate(ranked_local):
            copy_doc = dict(doc)
            if rank_idx < 2:
                m = re.match(r"^([a-zA-Z_]+)(\d+)$", str(doc.get("id", "")))
                if m:
                    prefix, num = m.group(1), int(m.group(2))
                    base_title = doc["text"].split(":", 1)[0].strip() if ":" in doc["text"] else ""
                    parts = [doc["text"]]
                    for offset in (-1, 1):
                        nb = self._lookup_corpus_doc(f"{prefix}{num + offset}")
                        if nb and nb.get("text"):
                            nb_title = nb["text"].split(":", 1)[0].strip() if ":" in nb["text"] else ""
                            if not base_title or nb_title == base_title:
                                if offset == -1:
                                    parts.insert(0, nb["text"])
                                else:
                                    parts.append(nb["text"])
                    copy_doc["text"] = "\n".join(parts)
            enriched_list.append(copy_doc)
        return enriched_list

    def _build_messages(self, question: str, passages: list[dict]) -> tuple[list[dict], dict[str, str]]:
        mode = "few_shot" if self.use_few_shot else "zero_shot"
        return build_quote_grounded_messages(
            question=question,
            passages=passages,
            mode=mode,
            variant=self.prompt_variant,
        )

    @staticmethod
    def _extract_usage(raw_msg) -> tuple[int, int]:
        if raw_msg is None:
            return 0, 0
        usage = getattr(raw_msg, "usage_metadata", None)
        if not usage:
            return 0, 0
        return (
            int(usage.get("input_tokens", 0)),
            int(usage.get("output_tokens", 0)),
        )

    @staticmethod
    def _parse_fallback_raw(raw_msg) -> QuoteGroundedExtraction | None:
        if raw_msg is None:
            return None
        content = str(getattr(raw_msg, "content", "") or "").strip()
        if not content:
            return None
        json_match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not json_match:
            return None
        try:
            data = json.loads(json_match.group(0))
            return QuoteGroundedExtraction(
                is_answerable=bool(data.get("is_answerable", False)),
                source_passage_id=str(data.get("source_passage_id", "NONE")),
                verbatim_quote=str(data.get("verbatim_quote", "")),
                atomic_answer=str(data.get("atomic_answer", "UNANSWERABLE")),
            )
        except Exception:
            return None

    @staticmethod
    def _segment_in_passage(norm_seg: str, norm_passage: str) -> bool:
        if not norm_seg:
            return False
        if norm_seg in norm_passage:
            return True
        matcher = SequenceMatcher(None, norm_seg, norm_passage)
        match = matcher.find_longest_match(0, len(norm_seg), 0, len(norm_passage))
        return (match.size / max(len(norm_seg), 1)) >= 0.85

    @classmethod
    def _verify_extraction(
        cls,
        extraction: QuoteGroundedExtraction,
        passage_map: dict[str, str],
        question: str = "",
    ) -> tuple[str, bool, str]:
        if not extraction.is_answerable:
            return "UNANSWERABLE", False, "llm_abstain"

        raw_answer = clean_surface_artifacts(extraction.atomic_answer)
        if not raw_answer or raw_answer.upper() == "UNANSWERABLE":
            return "UNANSWERABLE", False, "llm_abstain"

        answer = refine_atomic_answer(raw_answer, question)
        if len(answer.split()) > 15:
            return "UNANSWERABLE", False, "answer_too_long"

        norm_ans = normalize_span(answer)
        if not norm_ans:
            return "UNANSWERABLE", False, "empty_answer"

        candidate_texts: list[str] = []
        if extraction.source_passage_id in passage_map:
            candidate_texts.append(passage_map[extraction.source_passage_id])
        candidate_texts.extend(
            v for k, v in passage_map.items() if k != extraction.source_passage_id
        )

        raw_quote = extraction.verbatim_quote.strip()
        norm_quote = normalize_span(raw_quote)

        raw_segments = [
            s.strip() for s in re.split(r"\.\.\.|…", raw_quote) if len(normalize_span(s)) >= 6
        ]
        if not raw_segments and raw_quote:
            raw_segments = [raw_quote]

        matched_norm_passage: str | None = None
        if norm_quote:
            for raw_passage in candidate_texts:
                norm_passage = normalize_span(raw_passage)
                if cls._segment_in_passage(norm_quote, norm_passage):
                    matched_norm_passage = norm_passage
                    break
                if len(raw_segments) >= 2 and all(
                    cls._segment_in_passage(normalize_span(seg), norm_passage)
                    for seg in raw_segments
                ):
                    matched_norm_passage = norm_passage
                    break

        if matched_norm_passage is None:
            for raw_passage in candidate_texts:
                norm_passage = normalize_span(raw_passage)
                if re.search(rf"\b{re.escape(norm_ans)}\b", norm_passage):
                    return answer, True, "verified_answer_in_passage"
            return "UNANSWERABLE", False, "unverified_quote"

        if norm_ans in norm_quote or norm_ans in matched_norm_passage:
            return answer, True, "verified"

        stopwords = {"a", "an", "the", "of", "in", "on", "at", "and", "to"}
        ans_tokens = [t for t in norm_ans.split() if t not in stopwords]
        source_tokens = set(norm_quote.split()) | set(matched_norm_passage.split())
        if ans_tokens:
            coverage = sum(1 for t in ans_tokens if t in source_tokens) / len(ans_tokens)
            if coverage >= 0.85:
                return answer, True, "verified"

        return "UNANSWERABLE", False, "answer_not_in_quote"

    def _fetch_and_rerank_web(self, question: str) -> tuple[list[dict], float]:
        web_query = condense_web_query(question)
        raw_hits = self.web_searcher.search(web_query)
        web_docs = [
            {
                "id": f"web_{idx}",
                "text": f"{h['title']}: {h['snippet']}".strip(": "),
                "source": "web",
            }
            for idx, h in enumerate(raw_hits, start=1)
        ]
        ranked_web = self.reranker.rerank(
            question,
            web_docs,
            top_n=self.top_n_web,
            dedup_threshold=0.75,
        )
        web_top1 = ranked_web[0]["rerank_score"] if ranked_web else -99.0
        return ranked_web, web_top1

    def _run_llm_extraction(
        self,
        question: str,
        passages: list[dict],
        trajectory: list[dict],
        node_name: str = "quote_extract",
    ) -> tuple[str, bool, str, str, int, int, int]:
        messages, passage_map = self._build_messages(question, passages)

        parsed: QuoteGroundedExtraction | None = None
        llm_calls = 0
        in_tokens = 0
        out_tokens = 0

        for _ in range(2):
            try:
                response = self.structured_llm.invoke(messages)
                llm_calls += 1
                raw_msg = response.get("raw")
                u_in, u_out = self._extract_usage(raw_msg)
                in_tokens += u_in
                out_tokens += u_out
                parsed = response.get("parsed")
                if parsed is None:
                    parsed = self._parse_fallback_raw(raw_msg)
                if parsed is not None:
                    break
            except Exception as e:
                llm_calls += 1
                trajectory.append({"node": f"{node_name}_error", "error": str(e)})

        if parsed is None:
            final_answer = "UNANSWERABLE"
            is_verified = False
            reason = "parse_error"
            quote = ""
        else:
            final_answer, is_verified, reason = self._verify_extraction(
                parsed, passage_map, question=question
            )
            quote = parsed.verbatim_quote

        trajectory.append(
            {
                "node": node_name,
                "answer": final_answer,
                "verified": is_verified,
                "reason": reason,
                "quote": quote,
            }
        )
        return final_answer, is_verified, reason, quote, llm_calls, in_tokens, out_tokens

    def precompute_evidence(self, question: str) -> dict:
        if is_corrupt_question(question):
            return {
                "route": "abstain_corrupt",
                "local_top1": -99.0,
                "local_margin": 0.0,
                "web_top1": -99.0,
                "retrieved_ids": [],
                "selected_passages": [],
                "fallback_web_passages": [],
                "web_calls": 0,
            }

        raw_local = self.retriever.retrieve(question, top_k=self.top_k_retrieve)
        tagged_local = [{**d, "source": "local"} for d in raw_local]
        ranked_local = self.reranker.rerank(
            question,
            tagged_local,
            top_n=self.top_n_local,
            dedup_threshold=0.75,
        )

        retrieved_ids = [d["id"] for d in ranked_local]
        local_top1 = ranked_local[0]["rerank_score"] if ranked_local else -99.0
        local_top2 = ranked_local[1]["rerank_score"] if len(ranked_local) > 1 else -99.0
        local_margin = local_top1 - local_top2
        enriched_local = self._enrich_with_neighbors(ranked_local)

        local_entity_hit = has_entity_overlap(question, enriched_local[:2])

        if (local_top1 >= self.t_local_try or local_entity_hit) and not has_recent_temporal_cue(question):
            return {
                "route": "local_direct",
                "local_top1": local_top1,
                "local_margin": local_margin,
                "web_top1": -99.0,
                "retrieved_ids": retrieved_ids,
                "selected_passages": enriched_local,
                "fallback_web_passages": None,
                "web_calls": 0,
            }

        ranked_web, web_top1 = self._fetch_and_rerank_web(question)
        any_entity_hit = local_entity_hit or has_entity_overlap(question, ranked_web[:2])

        if max(local_top1, web_top1) < self.t_min_evidence and not any_entity_hit:
            return {
                "route": "abstain_low_score",
                "local_top1": local_top1,
                "local_margin": local_margin,
                "web_top1": web_top1,
                "retrieved_ids": retrieved_ids,
                "selected_passages": [],
                "fallback_web_passages": [],
                "web_calls": 1,
            }

        combined = ranked_web[:3] + enriched_local[:2]
        return {
            "route": "hybrid_web",
            "local_top1": local_top1,
            "local_margin": local_margin,
            "web_top1": web_top1,
            "retrieved_ids": retrieved_ids,
            "selected_passages": combined,
            "fallback_web_passages": [],
            "web_calls": 1,
        }

    def predict(
        self,
        question: str,
        precomputed_evidence: dict | None = None,
    ) -> Prediction:
        start_time = time.perf_counter()

        evidence = (
            precomputed_evidence
            if precomputed_evidence is not None
            else self.precompute_evidence(question)
        )

        route = evidence["route"]
        retrieved_ids = evidence["retrieved_ids"]
        web_calls = evidence["web_calls"]
        selected_passages = evidence["selected_passages"]
        web_top1 = evidence["web_top1"]

        trajectory = [
            {
                "node": "crag_route",
                "route": route,
                "local_top1": round(evidence["local_top1"], 4),
                "web_top1": round(web_top1, 4),
                "retrieved_ids": retrieved_ids,
            }
        ]

        if not selected_passages:
            elapsed = time.perf_counter() - start_time
            self.last_trajectory = trajectory
            self.last_llm_calls = 0
            self.last_diagnostics = {
                "route": route,
                "local_top1": evidence["local_top1"],
                "web_top1": web_top1,
                "verified": False,
                "abstain_reason": route,
                "verbatim_quote": "",
            }
            return Prediction(
                question=question,
                prediction="UNANSWERABLE",
                retrieved_ids=retrieved_ids,
                latency_s=elapsed,
                input_tokens=0,
                output_tokens=0,
                web_calls=web_calls,
            )

        (
            final_answer,
            is_verified,
            reason,
            quote,
            llm_calls,
            in_tokens,
            out_tokens,
        ) = self._run_llm_extraction(
            question, selected_passages, trajectory, node_name="quote_extract"
        )

        if (
            self.enable_web_fallback_on_abstain
            and route == "local_direct"
            and not is_verified
        ):
            fallback_web = evidence.get("fallback_web_passages")
            if fallback_web is None:
                fallback_web, web_top1 = self._fetch_and_rerank_web(question)
                web_calls += 1
            elif fallback_web:
                web_calls += 1

            web_entity_hit = has_entity_overlap(question, fallback_web[:2]) if fallback_web else False
            if fallback_web and (web_top1 >= self.t_min_evidence or web_entity_hit):
                route = "hybrid_web_fallback"
                hybrid_passages = fallback_web[:3] + selected_passages[:2]
                trajectory.append(
                    {
                        "node": "crag_fallback_web",
                        "route": route,
                        "web_top1": round(web_top1, 4),
                    }
                )
                (
                    fb_answer,
                    fb_verified,
                    fb_reason,
                    fb_quote,
                    fb_calls,
                    fb_in,
                    fb_out,
                ) = self._run_llm_extraction(
                    question,
                    hybrid_passages,
                    trajectory,
                    node_name="quote_extract_fallback",
                )
                llm_calls += fb_calls
                in_tokens += fb_in
                out_tokens += fb_out

                final_answer = fb_answer
                is_verified = fb_verified
                reason = fb_reason
                quote = fb_quote

        elapsed = time.perf_counter() - start_time
        self.last_trajectory = trajectory
        self.last_llm_calls = llm_calls
        self.last_diagnostics = {
            "route": route,
            "local_top1": evidence["local_top1"],
            "web_top1": web_top1,
            "verified": is_verified,
            "abstain_reason": reason,
            "verbatim_quote": quote,
        }

        return Prediction(
            question=question,
            prediction=final_answer,
            retrieved_ids=retrieved_ids,
            latency_s=elapsed,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            web_calls=web_calls,
        )