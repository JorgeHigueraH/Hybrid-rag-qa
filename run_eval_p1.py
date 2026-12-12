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
from src.pipelines.p1_no_rag import NoRAGPipeline


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

MODELS = [
    "qwen2.5:3b",
    "qwen2.5:7b",
    "llama3.1:8b",
]

DATA_PATH = "data/dev.json"
MAX_SAMPLES = 200

RESULTS_DIR = Path("results/p1")
PLOT_PATH = RESULTS_DIR / "p1_comparison.png"


# ---------------------------------------------------------
# OLLAMA MANAGEMENT
# ---------------------------------------------------------

def unload_ollama_model(model_name: str):
    """Unload the model from Ollama memory."""

    payload = json.dumps({
        "model": model_name,
        "keep_alive": 0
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
    """Warm up the pipeline before measuring performance."""

    for _ in range(2):
        pipeline.predict("What is 2 + 2?")


# ---------------------------------------------------------
# RESULTS STORAGE
# ---------------------------------------------------------

def save_results(
    pipeline: BaseQAPipeline,
    predictions: list,
    dataset: list[dict],
    metrics: dict
):
    """Save predictions and metrics to JSON files."""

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

    for pred_obj, gold_item in zip(predictions, dataset):
        record = asdict(pred_obj)

        record["gold_answer"] = gold_item["answer"]
        record["gold_context"] = gold_item["context"]

        records.append(record)

    predictions_path = RESULTS_DIR / f"{safe_name}_preds.json"
    metrics_path = RESULTS_DIR / f"{safe_name}_metrics.json"

    with open(predictions_path, "w", encoding="utf-8") as f:
        json.dump(
            records,
            f,
            indent=2,
            ensure_ascii=False
        )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            metrics,
            f,
            indent=2,
            ensure_ascii=False
        )


# ---------------------------------------------------------
# INTERLEAVED EVALUATION
# ---------------------------------------------------------

def evaluate_interleaved(
    p_zero: BaseQAPipeline,
    p_few: BaseQAPipeline,
    data_path: str = DATA_PATH,
    max_samples: int | None = MAX_SAMPLES,
) -> tuple[dict, dict]:
    """
    Evaluate Zero-shot and Few-shot on exactly the same questions.

    Execution order alternates to reduce order-related timing bias.
    """

    with open(data_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if not isinstance(dataset, list):
        raise ValueError("The evaluation dataset must be a JSON list.")

    if max_samples is not None:
        dataset = dataset[:max_samples]

    if not dataset:
        raise ValueError("The evaluation dataset is empty.")

    preds_zero = []
    preds_few = []

    desc_name = p_zero.name.replace("zero_shot_", "")

    progress_bar = tqdm(
        enumerate(dataset),
        total=len(dataset),
        desc=desc_name,
        dynamic_ncols=True
    )

    for idx, item in progress_bar:

        question = item["question"]

        # Alternate execution order to reduce systematic bias.
        if idx % 2 == 0:
            pz = p_zero.predict(question)
            pf = p_few.predict(question)
        else:
            pf = p_few.predict(question)
            pz = p_zero.predict(question)

        preds_zero.append(pz)
        preds_few.append(pf)

        progress_bar.set_postfix(
            z=f"{pz.latency_s:.3f}s",
            f=f"{pf.latency_s:.3f}s"
        )

    # Calculate metrics using the same evaluation dataset.
    metrics_zero = evaluate_pipeline(
        preds_zero,
        dataset
    )

    metrics_few = evaluate_pipeline(
        preds_few,
        dataset
    )

    # Save individual predictions and metrics.
    save_results(
        p_zero,
        preds_zero,
        dataset,
        metrics_zero
    )

    save_results(
        p_few,
        preds_few,
        dataset,
        metrics_few
    )

    return metrics_zero, metrics_few


# ---------------------------------------------------------
# COMPARISON TABLE
# ---------------------------------------------------------

def print_comparison_table(results_summary: list[dict]):
    """Print comparison between all evaluated configurations."""

    header = (
        f"{'Modelo':<14} | {'Modo':<10} | {'Global EM':>9} | "
        f"{'Global F1':>9} | {'Out Tok':>7} | {'Latencia':>8}"
    )

    print("\n" + header)
    print("-" * len(header))

    for r in results_summary:

        print(
            f"{r['model']:<14} | "
            f"{r['mode']:<10} | "
            f"{r['global_em']:>8.2f}% | "
            f"{r['global_f1']:>8.2f}% | "
            f"{r['avg_out_tokens']:>7.1f} | "
            f"{r['avg_latency_s']:>7.3f}s"
        )


# ---------------------------------------------------------
# SPEED VS ACCURACY PLOT
# ---------------------------------------------------------

def plot_speed_vs_accuracy(
    results_summary: list[dict],
    output_path: str = str(PLOT_PATH)
):
    """Generate the comparison plot for latency and accuracy."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(15, 6),
        sharex=True
    )

    colors = {
        "qwen2.5:3b": "#1f77b4",
        "qwen2.5:7b": "#2ca02c",
        "llama3.1:8b": "#d62728",
    }

    markers = {
        "zero_shot": "o",
        "few_shot": "^",
    }

    label_offsets = {
        ("qwen2.5:3b", "zero_shot"): (6, -13),
        ("qwen2.5:3b", "few_shot"): (-18, 10),
        ("qwen2.5:7b", "zero_shot"): (6, 7),
        ("qwen2.5:7b", "few_shot"): (6, -14),
        ("llama3.1:8b", "zero_shot"): (-18, 8),
        ("llama3.1:8b", "few_shot"): (6, 8),
    }

    metric_specs = [
        ("global_em", "Global Exact Match (%)"),
        ("global_f1", "Global Token F1 (%)"),
    ]

    for ax, (metric_key, y_label) in zip(axes, metric_specs):

        for model_name, color in colors.items():

            model_points = [
                r for r in results_summary
                if r["model"] == model_name
            ]

            model_points.sort(
                key=lambda x: (
                    0 if x["mode"] == "zero_shot" else 1
                )
            )

            # Connect Zero-shot and Few-shot configurations.
            if len(model_points) == 2:

                x_vals = [
                    p["avg_latency_s"]
                    for p in model_points
                ]

                y_vals = [
                    p[metric_key]
                    for p in model_points
                ]

                ax.plot(
                    x_vals,
                    y_vals,
                    linestyle="--",
                    color=color,
                    alpha=0.5
                )

            # Plot individual configurations.
            for point in model_points:

                x = point["avg_latency_s"]
                y = point[metric_key]
                mode = point["mode"]

                ax.scatter(
                    x,
                    y,
                    color=color,
                    marker=markers[mode],
                    s=110,
                    zorder=3,
                )

                short_mode = (
                    "0-shot"
                    if mode == "zero_shot"
                    else "few-shot"
                )

                offset = label_offsets.get(
                    (model_name, mode),
                    (6, 6)
                )

                ax.annotate(
                    f"{model_name} ({short_mode})",
                    (x, y),
                    textcoords="offset points",
                    xytext=offset,
                    fontsize=8.5,
                )

        ax.set_xlabel("Tiempo medio por pregunta (s)")
        ax.set_ylabel(y_label)
        ax.set_title(f"{y_label} vs Tiempo")
        ax.margins(0.22)
        ax.grid(True, linestyle=":", alpha=0.6)

    # Legend.
    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            marker="o",
            color="gray",
            linestyle="None",
            markersize=8,
            label="Zero-shot"
        ),
        plt.Line2D(
            [0],
            [0],
            marker="^",
            color="gray",
            linestyle="None",
            markersize=8,
            label="Few-shot"
        ),
    ]

    for model_name, color in colors.items():

        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                marker="s",
                color=color,
                linestyle="None",
                markersize=8,
                label=model_name
            )
        )

    fig.legend(
        handles=legend_handles,
        loc="upper center",
        ncol=5,
        frameon=True
    )

    plt.tight_layout(rect=[0, 0, 1, 0.91])

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        output,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nGráfica guardada en: {output}")


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

if __name__ == "__main__":

    summary = []

    for model_name in MODELS:

        print("\n" + "=" * 65)
        print(f"Evaluando modelo: {model_name}")
        print("=" * 65)

        p_zero = NoRAGPipeline(
            model_name=model_name,
            mode="zero_shot",
        )

        p_few = NoRAGPipeline(
            model_name=model_name,
            mode="few_shot"
        )

        try:

            # Warmup both configurations.
            print("\nWarmup Zero-shot...")
            warmup_pipeline(p_zero)

            print("Warmup Few-shot...")
            warmup_pipeline(p_few)

            # Interleaved evaluation.
            print("\nIniciando evaluación intercalada...")

            m_zero, m_few = evaluate_interleaved(
                p_zero,
                p_few,
                data_path=DATA_PATH,
                max_samples=MAX_SAMPLES
            )

            # Store results.
            summary.append({
                "model": model_name,
                "mode": "zero_shot",
                **m_zero
            })

            summary.append({
                "model": model_name,
                "mode": "few_shot",
                **m_few
            })

            print(f"\nEvaluación completada: {model_name}")

        finally:

            # Always release model resources.
            del p_zero
            del p_few

            unload_ollama_model(model_name)

            gc.collect()

    # Final comparison.
    print_comparison_table(summary)

    # Generate plot.
    plot_speed_vs_accuracy(
        summary,
        output_path=str(PLOT_PATH)
    )

    print("\nExperimento completado correctamente.")