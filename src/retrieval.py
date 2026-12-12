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

