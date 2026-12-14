import gc
import json
import time
import urllib.request
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.evaluate import compute_token_f1, evaluate_pipeline
from src.pipelines.p5_all_in_one import (
    AllInOneRAGPipeline,
    CachedCrossEncoderReranker,
    condense_web_query,
    has_entity_overlap,
    has_recent_temporal_cue,
    is_corrupt_question,
)
from src.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from src.web_search import CachedWebSearch


MODELS = [
    "qwen2.5:3b",
    "qwen2.5:7b",
    "llama3.1:8b",
    "gemma4:12b",
]

PROMPT_VARIANT = "v1_default"
RERANKER_MODEL = "BAAI/bge-reranker-large"
TOP_K_RETRIEVE = 40
TOP_N_LOCAL = 5
TOP_N_WEB = 4
N_FOLDS = 5

CONTEXTS_PATH = "data/contexts.json"
INDEX_DIR = "indexes"
WEB_CACHE_PATH = "indexes/web_cache.json"
RERANK_CACHE_PATH = "indexes/rerank_cache_p5.json"
DATA_PATH = "data/dev.json"
MAX_SAMPLES = 200

RESULTS_DIR = Path("results/p5")
PLOT_PATH = RESULTS_DIR / "p5_comparison.png"


def unload_ollama_model(model_name: str):
    payload = json.dumps({
        "model": model_name,
        "keep_alive": 0,
    }).encode("utf-8")

    req = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=5):
            pass
    except Exception as e:
        print(f"\nWarning: Could not unload {model_name}: {e}")


def _lookup_corpus_doc(retriever: HybridRetriever, doc_id: str) -> dict | None:
    for source in (retriever, getattr(retriever, "bm25_retriever", None), getattr(retriever, "dense_retriever", None)):
        if source is None:
            continue
        for attr in ("doc_map", "id_to_doc", "docs_by_id", "corpus_map"):
            store = getattr(source, attr, None)
            if isinstance(store, dict) and doc_id in store:
                val = store[doc_id]
                return val if isinstance(val, dict) else {"id": doc_id, "text": str(val)}
        for attr in ("docs", "corpus", "chunks", "documents"):
            seq = getattr(source, attr, None)
            if isinstance(seq, list):
                import re
                m = re.match(r"^([a-zA-Z_]+)(\d+)$", doc_id)
                if m:
                    idx = int(m.group(2))
                    if 0 <= idx < len(seq) and isinstance(seq[idx], dict) and seq[idx].get("id") == doc_id:
                        return seq[idx]
    return None


def _enrich_with_neighbors(retriever: HybridRetriever, ranked_local: list[dict]) -> list[dict]:
    import re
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
                    nb = _lookup_corpus_doc(retriever, f"{prefix}{num + offset}")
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


def precompute_raw_signals(
    dataset: list[dict],
    retriever: HybridRetriever,
    reranker: CachedCrossEncoderReranker,
    web_searcher: CachedWebSearch,
) -> list[dict]:
    signals = []
    for item in tqdm(dataset, desc="Precomputing RRF + Rerank + Web", dynamic_ncols=True):
        q = item["question"]
        if is_corrupt_question(q):
            signals.append({
                "corrupt": True,
                "ranked_local": [],
                "enriched_local": [],
                "ranked_web": [],
                "local_top1": -99.0,
                "web_top1": -99.0,
                "retrieved_ids": [],
            })
            continue

        raw_local = retriever.retrieve(q, top_k=TOP_K_RETRIEVE)
        tagged_local = [{**d, "source": "local"} for d in raw_local]
        ranked_local = reranker.rerank(
            q, tagged_local, top_n=TOP_N_LOCAL, dedup_threshold=0.75
        )
        local_top1 = ranked_local[0]["rerank_score"] if ranked_local else -99.0
        enriched_local = _enrich_with_neighbors(retriever, ranked_local)

        web_q = condense_web_query(q)
        raw_hits = web_searcher.search(web_q)
        web_docs = [
            {
                "id": f"web_{idx}",
                "text": f"{h['title']}: {h['snippet']}".strip(": "),
                "source": "web",
            }
            for idx, h in enumerate(raw_hits, start=1)
        ]
        ranked_web = reranker.rerank(
            q, web_docs, top_n=TOP_N_WEB, dedup_threshold=0.75
        )
        web_top1 = ranked_web[0]["rerank_score"] if ranked_web else -99.0

        signals.append({
            "corrupt": False,
            "ranked_local": ranked_local,
            "enriched_local": enriched_local,
            "ranked_web": ranked_web,
            "local_top1": local_top1,
            "web_top1": web_top1,
            "retrieved_ids": [d["id"] for d in ranked_local],
        })

    reranker.save_cache()
    return signals


def _best_binary_threshold(scores: list[float], labels: list[int]) -> float:
    candidates = sorted(set(round(s, 3) for s in scores if s > -90.0))
    if not candidates:
        return 0.0
    best_t = candidates[len(candidates) // 2]
    best_f1 = -1.0
    for t in candidates:
        tp = sum(1 for s, y in zip(scores, labels) if s >= t and y == 1)
        fp = sum(1 for s, y in zip(scores, labels) if s >= t and y == 0)
        fn = sum(1 for s, y in zip(scores, labels) if s < t and y == 1)
        if tp == 0:
            continue
        prec = tp / (tp + fp)
        rec = tp / (tp + fn)
        f1 = 2 * prec * rec / (prec + rec)
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
    return best_t


def build_oof_evidences(
    dataset: list[dict],
    signals: list[dict],
    n_folds: int = N_FOLDS,
) -> tuple[list[dict], list[tuple[float, float]]]:
    n = len(dataset)
    fold_ids = [idx % n_folds for idx in range(n)]
    oof_evidences: list[dict | None] = [None] * n
    fold_thresholds: list[tuple[float, float]] = []

    for fold in range(n_folds):
        train_idx = [i for i in range(n) if fold_ids[i] != fold and not signals[i]["corrupt"]]
        val_idx = [i for i in range(n) if fold_ids[i] == fold]

        min_scores = [max(signals[i]["local_top1"], signals[i]["web_top1"]) for i in train_idx]
        min_labels = [1 if dataset[i]["answer"] is not None else 0 for i in train_idx]
        t_min_evidence = min(_best_binary_threshold(min_scores, min_labels), -2.5)

        ans_train_idx = [i for i in train_idx if dataset[i]["answer"] is not None]
        local_scores = [signals[i]["local_top1"] for i in ans_train_idx]
        local_labels = [1 if dataset[i]["context"] is not None else 0 for i in ans_train_idx]
        raw_t_local = _best_binary_threshold(local_scores, local_labels)
        t_local_try = min(raw_t_local, -1.5)

        fold_thresholds.append((round(t_local_try, 4), round(t_min_evidence, 4)))

        for i in val_idx:
            q = dataset[i]["question"]
            sig = signals[i]
            if sig["corrupt"]:
                oof_evidences[i] = {
                    "route": "abstain_corrupt",
                    "local_top1": -99.0,
                    "local_margin": 0.0,
                    "web_top1": -99.0,
                    "retrieved_ids": [],
                    "selected_passages": [],
                    "fallback_web_passages": [],
                    "web_calls": 0,
                    "t_min_evidence": t_min_evidence,
                }
                continue

            local_top1 = sig["local_top1"]
            web_top1 = sig["web_top1"]
            enriched_local = sig["enriched_local"]
            ranked_web = sig["ranked_web"]

            local_entity_hit = has_entity_overlap(q, enriched_local[:2])
            any_entity_hit = local_entity_hit or has_entity_overlap(q, ranked_web[:2])

            if (local_top1 >= t_local_try or local_entity_hit) and not has_recent_temporal_cue(q):
                oof_evidences[i] = {
                    "route": "local_direct",
                    "local_top1": local_top1,
                    "local_margin": 0.0,
                    "web_top1": web_top1,
                    "retrieved_ids": sig["retrieved_ids"],
                    "selected_passages": enriched_local,
                    "fallback_web_passages": ranked_web,
                    "web_calls": 0,
                    "t_min_evidence": t_min_evidence,
                }
            elif max(local_top1, web_top1) < t_min_evidence and not any_entity_hit:
                oof_evidences[i] = {
                    "route": "abstain_low_score",
                    "local_top1": local_top1,
                    "local_margin": 0.0,
                    "web_top1": web_top1,
                    "retrieved_ids": sig["retrieved_ids"],
                    "selected_passages": [],
                    "fallback_web_passages": [],
                    "web_calls": 1,
                    "t_min_evidence": t_min_evidence,
                }
            else:
                oof_evidences[i] = {
                    "route": "hybrid_web",
                    "local_top1": local_top1,
                    "local_margin": 0.0,
                    "web_top1": web_top1,
                    "retrieved_ids": sig["retrieved_ids"],
                    "selected_passages": ranked_web[:3] + enriched_local[:2],
                    "fallback_web_passages": [],
                    "web_calls": 1,
                    "t_min_evidence": t_min_evidence,
                }

    return [e for e in oof_evidences if e is not None], fold_thresholds


def compute_diagnostic_metrics(
    predictions: list,
    diagnostics_list: list[dict],
    llm_calls_list: list[int],
    dataset: list[dict],
    prompt_variant: str = PROMPT_VARIANT,
) -> dict:
    local_f1s = []
    web_f1s = []
    verified_count = 0
    non_abstain_count = 0

    for pred_obj, diag, gold_item in zip(predictions, diagnostics_list, dataset):
        pred = pred_obj.prediction.strip()
        gold_ans = gold_item["answer"]
        gold_ctx = gold_item["context"]

        if pred != "UNANSWERABLE":
            non_abstain_count += 1
            if diag.get("verified"):
                verified_count += 1

        if gold_ans is not None:
            score = 0.0 if pred == "UNANSWERABLE" else compute_token_f1(pred, gold_ans)
            if gold_ctx is not None:
                local_f1s.append(score)
            else:
                web_f1s.append(score)

    latencies = sorted(p.latency_s for p in predictions)
    p95_idx = min(int(len(latencies) * 0.95), len(latencies) - 1)

    return {
        "prompt_variant": prompt_variant,
        "local_f1": round(sum(local_f1s) / len(local_f1s) * 100, 2) if local_f1s else 0.0,
        "web_f1": round(sum(web_f1s) / len(web_f1s) * 100, 2) if web_f1s else 0.0,
        "quote_verification_rate": round(
            verified_count / non_abstain_count * 100, 2
        ) if non_abstain_count > 0 else 0.0,
        "p95_latency_s": round(latencies[p95_idx], 3) if latencies else 0.0,
        "avg_llm_calls": round(sum(llm_calls_list) / len(llm_calls_list), 2),
    }


def save_results(
    pipeline: AllInOneRAGPipeline,
    predictions: list,
    trajectories: list[list[dict]],
    diagnostics_list: list[dict],
    llm_calls_list: list[int],
    dataset: list[dict],
    metrics: dict,
):
    safe_name = pipeline.name.replace(":", "_").replace("/", "_")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    for pred_obj, traj, diag, n_llm, gold_item in zip(
        predictions, trajectories, diagnostics_list, llm_calls_list, dataset
    ):
        record = asdict(pred_obj)
        record["prompt_variant"] = pipeline.prompt_variant
        record["llm_calls"] = n_llm
        record["diagnostics"] = diag
        record["trajectory"] = traj
        record["gold_answer"] = gold_item["answer"]
        record["gold_context"] = gold_item["context"]
        records.append(record)

    with open(RESULTS_DIR / f"{safe_name}_preds.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    with open(RESULTS_DIR / f"{safe_name}_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def print_comparison_table(results_summary: list[dict]):
    header = (
        f"{'Modelo':<13} | {'Global EM':>9} | {'Global F1':>9} | "
        f"{'Local F1':>8} | {'Web F1':>7} | {'LLM/Q':>5} | {'Latencia':>8}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in results_summary:
        print(
            f"{r['model']:<13} | "
            f"{r['global_em']:>8.2f}% | "
            f"{r['global_f1']:>8.2f}% | "
            f"{r['local_f1']:>7.2f}% | "
            f"{r['web_f1']:>6.2f}% | "
            f"{r['avg_llm_calls']:>5.2f} | "
            f"{r['avg_latency_s']:>7.3f}s"
        )


def plot_comparison(results_summary: list[dict], output_path: Path = PLOT_PATH):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#d62728"]

    for idx, (metric_key, title) in enumerate([
        ("global_em", "Global Exact Match (%)"),
        ("global_f1", "Global Token F1 (%)"),
    ]):
        ax = axes[idx]
        models = [r["model"] for r in results_summary]
        values = [r[metric_key] for r in results_summary]
        bars = ax.bar(models, values, color=colors[: len(models)], width=0.5)
        ax.set_ylabel(title)
        ax.set_title(f"[P5 ALL-IN-ONE] {title}")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.5,
                f"{val:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"\nGráfica guardada en: {output_path}")


if __name__ == "__main__":
    t_start_all = time.perf_counter()

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)[:MAX_SAMPLES]

    print("Cargando índices, Cross-Encoder y caché web...")
    bm25 = BM25Retriever(contexts_path=CONTEXTS_PATH, index_dir=INDEX_DIR)
    dense = DenseRetriever(contexts_path=CONTEXTS_PATH, index_dir=INDEX_DIR)
    hybrid_retriever = HybridRetriever(
        bm25_retriever=bm25,
        dense_retriever=dense,
        fusion_method="rrf",
    )
    web_searcher = CachedWebSearch(
        cache_path=WEB_CACHE_PATH,
        max_results=5,
        retry_empty_cache=True,
    )
    reranker = CachedCrossEncoderReranker(
        model_name=RERANKER_MODEL,
        cache_path=RERANK_CACHE_PATH,
    )

    signals = precompute_raw_signals(dataset, hybrid_retriever, reranker, web_searcher)
    oof_evidences, fold_thresholds = build_oof_evidences(dataset, signals, n_folds=N_FOLDS)
    print(f"Umbrales OOF (t_local_try, t_min_evidence) por fold: {fold_thresholds}")

    reranker.unload()
    del dense
    gc.collect()

    summary = []

    for model_name in MODELS:
        print("\n" + "=" * 70)
        print(f"Evaluando P5 All-in-One: {model_name}")
        print("=" * 70)

        try:
            pipeline = AllInOneRAGPipeline(
                retriever=hybrid_retriever,
                web_searcher=web_searcher,
                reranker=reranker,
                model_name=model_name,
                top_k_retrieve=TOP_K_RETRIEVE,
                top_n_local=TOP_N_LOCAL,
                top_n_web=TOP_N_WEB,
                use_few_shot=True,
                prompt_variant=PROMPT_VARIANT,
                enable_web_fallback_on_abstain=True,
            )

            for _ in range(2):
                pipeline.predict("What is 2 + 2?", precomputed_evidence=oof_evidences[0])

            preds = []
            trajs = []
            diags = []
            llm_calls_list = []

            for item, ev in tqdm(
                zip(dataset, oof_evidences),
                total=len(dataset),
                desc=f"p5_{model_name}",
                dynamic_ncols=True,
            ):
                pipeline.t_min_evidence = ev.get("t_min_evidence", pipeline.t_min_evidence)
                pred = pipeline.predict(item["question"], precomputed_evidence=ev)
                preds.append(pred)
                trajs.append(pipeline.last_trajectory)
                diags.append(pipeline.last_diagnostics)
                llm_calls_list.append(pipeline.last_llm_calls)

            official_metrics = evaluate_pipeline(preds, dataset)
            diag_metrics = compute_diagnostic_metrics(
                preds, diags, llm_calls_list, dataset, prompt_variant=PROMPT_VARIANT
            )
            metrics = {**official_metrics, **diag_metrics}

            save_results(
                pipeline, preds, trajs, diags, llm_calls_list, dataset, metrics
            )
            summary.append({"model": model_name, **metrics})

            del pipeline
            gc.collect()

        finally:
            unload_ollama_model(model_name)
            gc.collect()

    print_comparison_table(summary)
    plot_comparison(summary, output_path=PLOT_PATH)
    elapsed_total = (time.perf_counter() - t_start_all) / 60.0
    print(f"\nExperimento P5 completado en {elapsed_total:.2f} minutos.")