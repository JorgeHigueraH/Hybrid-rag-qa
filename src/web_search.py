import json
import re
import time
from pathlib import Path

from ddgs import DDGS


class CachedWebSearch:
    def __init__(
        self,
        cache_path: str | Path = "indexes/web_cache.json",
        max_results: int = 5,
        sleep_s: float = 0.6,
        retry_empty_cache: bool = True,
    ):
        self.cache_path = Path(cache_path)
        self.max_results = max_results
        self.sleep_s = sleep_s
        self.retry_empty_cache = retry_empty_cache
        self.cache: dict[str, list[dict]] = self._load_cache()

    def _load_cache(self) -> dict[str, list[dict]]:
        if self.cache_path.exists():
            with open(self.cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_cache(self):
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.cache_path, "w", encoding="utf-8") as f:
            json.dump(self.cache, f, indent=2, ensure_ascii=False)

    @staticmethod
    def _normalize_query(query: str) -> str:
        q = str(query).strip().lower()
        q = q.replace("’", "'").replace("“", '"').replace("”", '"')
        return " ".join(q.split())

    @staticmethod
    def _fallback_keyword_query(query: str) -> str:
        stopwords = {
            "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
            "is", "are", "was", "were", "did", "do", "does", "the", "a", "an", "in",
            "on", "at", "of", "for", "to", "from", "by", "with", "as", "that", "it",
            "called", "named",
        }
        cleaned = str(query).replace("’", "'")
        tokens = re.findall(r"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?(?:-[a-zA-Z0-9]+)*", cleaned.lower())
        keywords = [t for t in tokens if t not in stopwords]
        return " ".join(keywords[:9]) if keywords else str(query).strip()

    def _query_ddgs(self, q_str: str) -> list[dict]:
        results: list[dict] = []
        for attempt in range(2):
            try:
                with DDGS() as ddgs:
                    raw_hits = list(
                        ddgs.text(
                            q_str,
                            max_results=self.max_results,
                            region="us-en",
                            safesearch="off",
                        )
                    )
                for hit in raw_hits:
                    title = str(hit.get("title", "")).strip()
                    snippet = str(hit.get("body", "")).strip()
                    url = str(hit.get("href", "")).strip()
                    if title or snippet:
                        results.append(
                            {
                                "title": title,
                                "snippet": snippet,
                                "url": url,
                            }
                        )
                time.sleep(self.sleep_s)
                if results:
                    return results
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return results

    def search(self, query: str) -> list[dict]:
        clean_q = str(query).strip().replace("’", "'")
        norm_q = self._normalize_query(clean_q)
        if not norm_q:
            return []

        if norm_q in self.cache:
            cached_hits = self.cache[norm_q]
            if cached_hits or not self.retry_empty_cache:
                return cached_hits[: self.max_results]

        results = self._query_ddgs(clean_q)

        # Fallback a consulta condensada si la pregunta completa devolvió 0 resultados
        if not results:
            kw_q = self._fallback_keyword_query(clean_q)
            if kw_q and self._normalize_query(kw_q) != norm_q:
                results = self._query_ddgs(kw_q)

        # Solo persistir en caché si hay resultados válidos (nunca cachear [])
        if results:
            self.cache[norm_q] = results
            self._save_cache()

        return results[: self.max_results]