import json
import pickle
import re
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def load_corpus(contexts_path: str | Path) -> list[dict]:
    with open(contexts_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        return [{"id": str(k), "text": str(v)} for k, v in raw.items()]

    corpus = []
    for idx, item in enumerate(raw):
        doc_id = str(item.get("id", item.get("doc_id", idx)))
        text = str(item.get("text", item.get("context", "")))
        corpus.append({"id": doc_id, "text": text})
    return corpus


class BM25Retriever:
    def __init__(
        self,
        contexts_path: str | Path = "data/contexts.json",
        index_dir: str | Path = "indexes",
    ):
        self.index_path = Path(index_dir) / "bm25_index.pkl"
        self.corpus = load_corpus(contexts_path)

        if self.index_path.exists():
            with open(self.index_path, "rb") as f:
                self.bm25 = pickle.load(f)
        else:
            tokenized_corpus = [self._tokenize(doc["text"]) for doc in self.corpus]
            self.bm25 = BM25Okapi(tokenized_corpus)
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.index_path, "wb") as f:
                pickle.dump(self.bm25, f)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        tokens = self._tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            doc = self.corpus[int(idx)]
            results.append(
                {
                    "id": doc["id"],
                    "text": doc["text"],
                    "score": float(scores[int(idx)]),
                }
            )
        return results


class DenseRetriever:
    def __init__(
        self,
        contexts_path: str | Path = "data/contexts.json",
        index_dir: str | Path = "indexes",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
    ):
        self.corpus = load_corpus(contexts_path)
        self.model = SentenceTransformer(embedding_model)
        safe_name = embedding_model.replace("/", "_")
        self.emb_path = Path(index_dir) / f"dense_{safe_name}.npy"

        if self.emb_path.exists():
            self.embeddings = np.load(self.emb_path)
        else:
            texts = [doc["text"] for doc in self.corpus]
            self.embeddings = self.model.encode(
                texts,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=True,
            )
            self.emb_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(self.emb_path, self.embeddings)

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        query_emb = self.model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores = np.dot(self.embeddings, query_emb)
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            doc = self.corpus[int(idx)]
            results.append(
                {
                    "id": doc["id"],
                    "text": doc["text"],
                    "score": float(scores[int(idx)]),
                }
            )
        return results

class HybridRetriever:
    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        fusion_method: str = "rrf",
        rrf_k: int = 60,
        alpha: float = 0.5,
    ):
        if fusion_method not in ("rrf", "weighted"):
            raise ValueError("fusion_method must be 'rrf' or 'weighted'")
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.fusion_method = fusion_method
        self.rrf_k = rrf_k
        self.alpha = alpha

    @staticmethod
    def _min_max_normalize(results: list[dict]) -> dict[str, float]:
        if not results:
            return {}
        scores = [r["score"] for r in results]
        min_s = min(scores)
        max_s = max(scores)
        if max_s - min_s == 0:
            return {r["id"]: 1.0 for r in results}
        return {
            r["id"]: (r["score"] - min_s) / (max_s - min_s)
            for r in results
        }

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        candidate_k = max(top_k * 4, 15)
        bm25_results = self.bm25.retrieve(query, top_k=candidate_k)
        dense_results = self.dense.retrieve(query, top_k=candidate_k)

        doc_texts: dict[str, str] = {}
        for item in bm25_results:
            doc_texts[item["id"]] = item["text"]
        for item in dense_results:
            doc_texts[item["id"]] = item["text"]

        fused_scores: dict[str, float] = {doc_id: 0.0 for doc_id in doc_texts}

        if self.fusion_method == "rrf":
            for rank, item in enumerate(bm25_results, start=1):
                fused_scores[item["id"]] += 1.0 / (self.rrf_k + rank)
            for rank, item in enumerate(dense_results, start=1):
                fused_scores[item["id"]] += 1.0 / (self.rrf_k + rank)
        else:
            bm25_norm = self._min_max_normalize(bm25_results)
            dense_norm = self._min_max_normalize(dense_results)
            for doc_id in doc_texts:
                s_dense = dense_norm.get(doc_id, 0.0)
                s_bm25 = bm25_norm.get(doc_id, 0.0)
                fused_scores[doc_id] = (
                    self.alpha * s_dense + (1.0 - self.alpha) * s_bm25
                )

        ranked_ids = sorted(
            fused_scores.keys(),
            key=lambda doc_id: fused_scores[doc_id],
            reverse=True,
        )[:top_k]

        return [
            {
                "id": doc_id,
                "text": doc_texts[doc_id],
                "score": float(fused_scores[doc_id]),
            }
            for doc_id in ranked_ids
        ]