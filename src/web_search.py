import json
import time
from pathlib import Path


from ddgs import DDGS



class CachedWebSearch:
    def __init__(
        self,
        cache_path: str | Path = "indexes/web_cache.json",
        max_results: int = 3,
        sleep_s: float = 0.6,
    ):
        self.cache_path = Path(cache_path)
        self.max_results = max_results
        self.sleep_s = sleep_s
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
        return " ".join(query.strip().lower().split())

    def search(self, query: str) -> list[dict]:
        norm_q = self._normalize_query(query)
        if not norm_q:
            return []

        if norm_q in self.cache:
            return self.cache[norm_q][: self.max_results]

        results: list[dict] = []
        for attempt in range(2):
            try:
                with DDGS() as ddgs:
                    raw_hits = list(
                        ddgs.text(
                            query.strip(),
                            max_results=self.max_results,
                            region="wt-wt",
                            safesearch="off",
                        )
                    )
                for hit in raw_hits:
                    results.append(
                        {
                            "title": str(hit.get("title", "")).strip(),
                            "snippet": str(hit.get("body", "")).strip(),
                            "url": str(hit.get("href", "")).strip(),
                        }
                    )
                time.sleep(self.sleep_s)
                break
            except Exception:
                time.sleep(1.5 * (attempt + 1))

        self.cache[norm_q] = results
        self._save_cache()
        return results[: self.max_results]