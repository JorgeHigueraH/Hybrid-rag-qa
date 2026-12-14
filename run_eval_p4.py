import gc
import json
import urllib.request
from dataclasses import asdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.base import BaseQAPipeline
from src.evaluate import evaluate_pipeline
from src.pipelines.p4_agentic_rag import AgenticRAGPipeline
from src.prompts import get_prompt_variants
from src.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from src.web_search import CachedWebSearch


MODELS = [
    "qwen2.5:3b",
    "qwen2.5:7b",
    "llama3.1:8b",
    "gemma4:12b"
]

PROMPT_CONFIGS = [
    (mode, variant)
    for mode in ("zero_shot", "few_shot")
    for variant in get_prompt_variants("rag_qa")
]

TOP_K = 3
MAX_STEPS = 2
CONTEXTS_PATH = "data/contexts.json"
INDEX_DIR = "indexes"
WEB_CACHE_PATH = "indexes/web_cache.json"
DATA_PATH = "data/dev.json"
MAX_SAMPLES = 200

RESULTS_DIR = Path("results/p4")
PLOT_PATH = RESULTS_DIR / "p4_comparison.png"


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


def warmup_pipeline(pipeline: BaseQAPipeline):
    for _ in range(2):
        pipeline.predict("What is 2 + 2?")


def save_results(
    pipeline: AgenticRAGPipeline,
    predictions: list,
    trajectories: list[list[dict]],
    llm_calls_list: list[int],
    dataset: list[dict],
    metrics: dict,
):
    if len(predictions) != len(dataset):
        raise ValueError(
            f"Prediction count ({len(predictions)}) does not match "
            f"dataset size ({len(dataset)}) for {pipeline.name}"
        )

    safe_name = (
        pipeline.name
        .replace(":", "_")
        .replace("/", "_")
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    records = []
    for pred_obj, traj, n_llm, gold_item in zip(
        predictions, trajectories, llm_calls_list, dataset
    ):
        record = asdict(pred_obj)
        record["llm_calls"] = n_llm
        record["trajectory"] = traj
        record["gold_answer"] = gold_item["answer"]
        record["gold_context"] = gold_item["context"]
        records.append(record)

    predictions_path = RESULTS_DIR / f"{safe_name}_preds.json"
    metrics_path = RESULTS_DIR / f"{safe_name}_metrics.json"

    with open(predictions_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def evaluate_interleaved(
    pipelines: list[AgenticRAGPipeline],
    data_path: str = DATA_PATH,
    max_samples: int | None = MAX_SAMPLES,
) -> list[dict]:
    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if not isinstance(dataset, list):
        raise ValueError("The evaluation dataset must be a JSON list.")

    if max_samples is not None:
        dataset = dataset[:max_samples]

    if not dataset:
        raise ValueError("The evaluation dataset is empty.")

    n_pipes = len(pipelines)
    all_preds = [[] for _ in range(n_pipes)]
    all_trajs = [[] for _ in range(n_pipes)]
    all_llm_calls = [[] for _ in range(n_pipes)]

    desc_name = f"agentic_{pipelines[0].model_name}"
    progress_bar = tqdm(
        enumerate(dataset),
        total=len(dataset),
        desc=desc_name,
        dynamic_ncols=True,
    )

    for idx, item in progress_bar:
        question = item["question"]
        order = [(idx + offset) % n_pipes for offset in range(n_pipes)]

        step_preds = [None] * n_pipes
        step_trajs = [None] * n_pipes
        step_llms = [None] * n_pipes

        for pipe_idx in order:
            pipe = pipelines[pipe_idx]
            step_preds[pipe_idx] = pipe.predict(question)
            step_trajs[pipe_idx] = pipe.last_trajectory
            step_llms[pipe_idx] = pipe.last_llm_calls

        for pipe_idx in range(n_pipes):
            all_preds[pipe_idx].append(step_preds[pipe_idx])
            all_trajs[pipe_idx].append(step_trajs[pipe_idx])
            all_llm_calls[pipe_idx].append(step_llms[pipe_idx])

        progress_bar.set_postfix(
            lat=f"{step_preds[0].latency_s:.3f}s",
            web=step_preds[0].web_calls,
        )

    metrics_list = []
    for pipeline, preds, trajs, llm_calls in zip(
        pipelines, all_preds, all_trajs, all_llm_calls
    ):
        metrics = evaluate_pipeline(preds, dataset)
        metrics["avg_web_calls"] = sum(p.web_calls for p in preds) / len(preds)
        metrics["avg_llm_calls"] = sum(llm_calls) / len(llm_calls)
        save_results(pipeline, preds, trajs, llm_calls, dataset, metrics)
        metrics_list.append(metrics)

    return metrics_list


def print_comparison_table(results_summary: list[dict]):
    header = (
        f"{'Modelo':<13} | {'Modo':<9} | {'Variante':<13} | "
        f"{'Global EM':>9} | {'Global F1':>9} | {'Web/Q':>5} | "
        f"{'LLM/Q':>5} | {'Latencia':>8}"
    )

    print("\n" + header)
    print("-" * len(header))

    for r in results_summary:
        print(
            f"{r['model']:<13} | "
            f"{r['mode']:<9} | "
            f"{r['variant']:<13} | "
            f"{r['global_em']:>8.2f}% | "
            f"{r['global_f1']:>8.2f}% | "
            f"{r['avg_web_calls']:>5.2f} | "
            f"{r['avg_llm_calls']:>5.2f} | "
            f"{r['avg_latency_s']:>7.3f}s"
        )


def plot_speed_vs_accuracy(
    results_summary: list[dict],
    output_path: str = str(PLOT_PATH),
):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    colors = {
        "qwen2.5:3b": "#1f77b4",
        "qwen2.5:7b": "#2ca02c",
        "llama3.1:8b": "#d62728",
        "gemma4:12b": "#9467bd",
    }

    markers = {
        ("zero_shot", "v1_default"): "o",
        ("zero_shot", "v2_extractive"): "s",
        ("few_shot", "v1_default"): "^",
        ("few_shot", "v2_extractive"): "D",
    }

    short_labels = {
        ("zero_shot", "v1_default"): "0s-v1",
        ("zero_shot", "v2_extractive"): "0s-v2",
        ("few_shot", "v1_default"): "fs-v1",
        ("few_shot", "v2_extractive"): "fs-v2",
    }

    metric_specs = [
        ("global_em", "Global Exact Match (%)"),
        ("global_f1", "Global Token F1 (%)"),
    ]

    for col_idx, (metric_key, y_label) in enumerate(metric_specs):
        ax = axes[col_idx]

        for model_name, color in colors.items():
            points = [
                r for r in results_summary
                if r["model"] == model_name
            ]

            for point in points:
                cfg = (point["mode"], point["variant"])
                x = point["avg_latency_s"]
                y = point[metric_key]

                ax.scatter(
                    x,
                    y,
                    color=color,
                    marker=markers.get(cfg, "o"),
                    s=95,
                    zorder=3,
                )

                ax.annotate(
                    f"{model_name.split(':')[0]} ({short_labels.get(cfg, '')})",
                    (x, y),
                    textcoords="offset points",
                    xytext=(5, 5),
                    fontsize=8,
                )

        ax.set_xlabel("Tiempo medio por pregunta (s)")
        ax.set_ylabel(y_label)
        ax.set_title(f"[AGENTIC-RAG] {y_label} vs Tiempo")
        ax.margins(0.20)
        ax.grid(True, linestyle=":", alpha=0.6)

    legend_handles = []
    for cfg, marker in markers.items():
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker=marker,
                color="gray",
                linestyle="None",
                markersize=8,
                label=f"{cfg[0]} ({cfg[1]})",
            )
        )

    for model_name, color in colors.items():
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="s",
                color=color,
                linestyle="None",
                markersize=8,
                label=model_name,
            )
        )

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=4,
        frameon=True,
    )

    plt.tight_layout(rect=[0, 0, 1, 0.91])

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print(f"\nGráfica guardada en: {output}")


if __name__ == "__main__":
    print("Cargando índices y caché web...")
    bm25 = BM25Retriever(
        contexts_path=CONTEXTS_PATH,
        index_dir=INDEX_DIR,
    )
    dense = DenseRetriever(
        contexts_path=CONTEXTS_PATH,
        index_dir=INDEX_DIR,
    )
    hybrid_retriever = HybridRetriever(
        bm25_retriever=bm25,
        dense_retriever=dense,
        fusion_method="rrf",
    )
    web_searcher = CachedWebSearch(
        cache_path=WEB_CACHE_PATH,
        max_results=3,
    )

    summary = []

    for model_name in MODELS:
        print("\n" + "=" * 70)
        print(f"Evaluando modelo agéntico: {model_name}")
        print("=" * 70)

        try:
            pipelines = [
                AgenticRAGPipeline(
                    retriever=hybrid_retriever,
                    web_searcher=web_searcher,
                    model_name=model_name,
                    mode=mode,
                    top_k=TOP_K,
                    max_steps=MAX_STEPS,
                    synth_variant=variant,
                )
                for mode, variant in PROMPT_CONFIGS
            ]

            for pipe in pipelines:
                warmup_pipeline(pipe)

            metrics_list = evaluate_interleaved(
                pipelines=pipelines,
                data_path=DATA_PATH,
                max_samples=MAX_SAMPLES,
            )

            for (mode, variant), metrics in zip(PROMPT_CONFIGS, metrics_list):
                summary.append({
                    "model": model_name,
                    "mode": mode,
                    "variant": variant,
                    **metrics,
                })

            del pipelines
            gc.collect()

            print(f"\nEvaluación completada: {model_name}")

        finally:
            unload_ollama_model(model_name)
            gc.collect()

    print_comparison_table(summary)
    plot_speed_vs_accuracy(summary, output_path=str(PLOT_PATH))
    print("\nExperimento P4 completado correctamente.")