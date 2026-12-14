# 🔍 Hybrid-RAG & Verified CRAG: Factual Question Answering with Abstention (`UNANSWERABLE`)

**Choose your language / Elige tu idioma:** [🇺🇸 English Version](#-english-version) | [🇪🇸 Versión en Español](#-versión-en-español)

---

## 🇺🇸 English Version

### 1. Project Overview

This repository implements and benchmarks **five incremental Question Answering (QA) architectures (`P1` to `P5`)** designed to answer open-domain factual questions locally via **Ollama**, combining a local document corpus with live web search while enforcing strict abstention (`UNANSWERABLE`) whenever a query is malformed, ambiguous, or lacks sufficient evidence.

Rather than jumping directly into a single monolithic system, each phase isolates a specific architectural component—parametric memory, sparse vs. dense retrieval, Reciprocal Rank Fusion (RRF), tool-calling agents in LangGraph, and a deterministic **Corrective RAG (CRAG)** pipeline with neural cross-encoder reranking, neighbor chunk expansion, and literal quote verification.

Across four open-weight models (`qwen2.5:3b`, `qwen2.5:7b`, `llama3.1:8b`, and `gemma4:12b`), the system scales from a **17.50% Global Exact Match** baseline in `P1` (*No-RAG*) up to **81.00% Global Exact Match and 86.72% Global Token F1** in `P5` (*All-in-One Verified CRAG*), keeping average inference cost down to **1.06 LLM calls per question** and **1.533 s** average latency.

---

### 2. Repository Architecture & Module Breakdown

```text
hybrid-rag-qa/
├── data/
│   ├── contexts.json                  # Local document corpus (chunked encyclopedic articles)
│   └── dev.json                       # Evaluation benchmark (200 samples: answerable + UNANSWERABLE)
├── indexes/                           # Persisted disk indexes and deterministic caches
│   ├── bm25_index.pkl                 # Precomputed BM25 lexical index
│   ├── dense_index.*                  # Precomputed dense vector embeddings and metadata
│   ├── web_cache.json                 # Persistent web search cache
│   └── rerank_cache_p5.json           # SHA-256 disk cache of Cross-Encoder logits
├── results/                           # Isolated predictions, metrics, and plots per phase
│   ├── p1/                            # Results and p1_comparison.png
│   ├── p2/                            # Results and p2_comparison.jpg
│   ├── p3/                            # Results and p3_comparison.png
│   ├── p4/                            # Results, agent trajectories, and p4_comparison.png
│   └── p5/                            # Results, CRAG diagnostics, and p5_comparison.png
├── src/
│   ├── base.py                        # Abstract BaseQAPipeline interface and Prediction dataclass
│   ├── evaluate.py                    # Global EM, Token F1, Abstain P/R/F1, Recall@k, and MRR
│   ├── prompts.py                     # Centralized versioned prompt registry (zero-shot & few-shot)
│   ├── retrieval.py                   # BM25Retriever, DenseRetriever, and HybridRetriever (RRF)
│   ├── web_search.py                  # CachedWebSearch client with persistent JSON storage
│   └── pipelines/
│       ├── p1_no_rag.py               # Phase 1: Closed-book QA without external context
│       ├── p2_mono_rag.py             # Phase 2: Retrieve-then-Read with single retriever (BM25 / Dense)
│       ├── p3_hybrid_rag.py           # Phase 3: Retrieve-then-Read with RRF hybrid fusion
│       ├── p4_agentic_rag.py          # Phase 4: LangGraph state-machine agent with tool calling
│       └── p5_all_in_one.py           # Phase 5: CRAG + Cross-Encoder + Neighbor Stitching + Quote Verifier
├── run_eval_p1.py                     # Evaluation & plotting script for P1
├── run_eval_p2.py                     # Evaluation & plotting script for P2
├── run_eval_p3.py                     # Evaluation & plotting script for P3
├── run_eval_p4.py                     # Evaluation & plotting script for P4
├── run_eval_p5.py                     # Out-of-Fold calibration, evaluation & diagnostics for P5
├── requirements.txt                   # Python dependencies
└── README.md
```

#### Core Modules (`src/`)
* **`src/base.py`:** Defines the `BaseQAPipeline` contract and the standardized `Prediction` dataclass (`question`, `prediction`, `retrieved_ids`, `latency_s`, `input_tokens`, `output_tokens`, `web_calls`), ensuring all five architectures share the exact same evaluation interface.
* **`src/evaluate.py`:** Normalizes surface strings (lowercasing, stripping punctuation, English articles `a/an/the`, and redundant whitespace) and computes:
  * **Global EM & Global Token F1:** Evaluated over 100% of the dataset (answerable + unanswerable). Token F1 (equivalent to ROUGE-1 F1) replaces BLEU-4, which collapses to `0.0` on atomic 1–3 word factual answers.
  * **Local F1, Web F1 & Abstain Precision / Recall / F1:** Separates local extraction accuracy, external web rescue accuracy, and true `UNANSWERABLE` detection (preventing over-abstaining models from artificially inflating EM).
  * **Retrieval Metrics (`Recall@1`, `Recall@3`, `MRR`):** Measures ranking quality against `gold_context`.
* **`src/prompts.py`:** Centralizes all system and few-shot templates (`PROMPT_REGISTRY`) indexed by task (`no_rag`, `rag_qa`, `agent_decision`, `quote_grounded`), variant (`v1_default`, `v2_verified`, `v2_extractive`, `v2_corrective`), and regime (`zero_shot` vs. `few_shot`).
* **`src/retrieval.py`:** Implements sparse lexical retrieval (`BM25Retriever`), dense semantic similarity (`DenseRetriever`), and rank-based fusion (`HybridRetriever`) via **Reciprocal Rank Fusion ($k=60$)**:
  $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{BM25}}(d)} + \frac{1}{k + \text{rank}_{\text{Dense}}(d)}$$
* **`src/web_search.py`:** Wraps external search (`CachedWebSearch`) with disk persistence in `indexes/web_cache.json` so model comparisons remain reproducible and free from network variance.
* **`run_eval_p1.py` – `run_eval_p5.py`:** Benchmark runners featuring warmup passes, interleaved configuration rotation to prevent ordering bias, explicit VRAM release (`keep_alive=0` + `gc.collect()`), and automated metric/plot generation. `run_eval_p5.py` additionally calibrates CRAG thresholds using **5-fold Out-Of-Fold (OOF) cross-validation** to prevent data leakage.

---

### 3. Incremental Evolution of the Pipelines (`P1` – `P5`)

1. **P1 — No-RAG (`p1_no_rag.py`):**
   * *Design:* Pure closed-book inference (`temperature=0`, `ShortAnswer` Pydantic schema) comparing `v1_default` vs. `v2_verified` (3-step parametric certainty check).
   * *Takeaway:* Establishes the parametric lower bound (`17.50%–30.00% EM`) and exposes high hallucination rates when external grounding is absent.

2. **P2 — Mono-RAG (`p2_mono_rag.py`):**
   * *Design:* Standard *Retrieve-then-Read* (`top_k=3`) contrasting sparse `BM25` against `Dense` embeddings across `v1_default` and `v2_extractive` prompts.
   * *Takeaway:* Grounding yields the largest single leap (+35 to +40 EM points). However, `BM25` struggles with lexical paraphrases while `Dense` loses precision on exact dates and rare proper nouns.

3. **P3 — Hybrid RAG (`p3_hybrid_rag.py`):**
   * *Design:* Retrieves an expanded candidate pool (`candidate_k = max(top_k * 4, 15)`) from both `BM25` and `Dense`, merges rankings with **RRF ($k=60$)** without score-scale calibration issues, and feeds `top_k=3` passages to the LLM.
   * *Takeaway:* Stabilizes local retrieval (`58.50% EM / 65.56% F1` on `llama3.1:8b`), but cutting off at `top_k=3` without a neural reranker still misses valid passages ranked 5–25, and out-of-corpus questions remain unsolvable.

4. **P4 — Agentic RAG (`p4_agentic_rag.py`):**
   * *Design:* A **LangGraph** state machine (`StateGraph`, `max_steps=2`) where `agent_reason` uses native tool calling (`bind_tools`) to decide between answering immediately, refining local search (`refine_local_search`), or querying the web (`web_search`), followed by a decoupled `synthesize_answer` extractor.
   * *Takeaway:* Rescues external-knowledge queries (`qwen2.5:7b` reaches **70.00% EM / 79.05% F1**), but incurs high overhead (~3.0 LLM calls/question, `2.2–3.9 s`) and depends heavily on each model's tool-calling reliability.

5. **P5 — All-in-One Verified CRAG (`p5_all_in_one.py`):**
   * *Design:* Replaces multi-turn agentic loops with a deterministic **Corrective RAG (CRAG)** cascade and single-pass verified extraction:
     * **Wide Hybrid Retrieval + Cross-Encoder:** Pulls `top_k=40` RRF candidates and reranks them with `BAAI/bge-reranker-large`, filtering near-duplicates (`dedup_threshold=0.75`) and caching scores via SHA-256 hashes (`indexes/rerank_cache_p5.json`).
     * **Document Neighborhood Stitching (`_enrich_with_neighbors`):** Concatenates adjacent chunks ($c_{i-1}, c_{i+1}$) from the same article onto the Top-2 local hits, repairing mid-fact chunk boundary splits.
     * **Local-First CRAG Routing:** Combines Cross-Encoder logits (`t_local_try`), named-entity overlap (`has_entity_overlap`), and temporal cues (`has_recent_temporal_cue`) to answer locally with **0 web calls** when confident, triggering a cascaded hybrid web fallback only if local evidence is insufficient or local extraction abstains.
     * **Quote-First Extraction & Deterministic Verification:** Enforces `QuoteGroundedExtraction` via `json_schema`, requiring the LLM to copy a contiguous `verbatim_quote` and passage ID before generating `atomic_answer`. A Python verifier (`_verify_extraction`) checks substring existence in the source passage, rejecting ungrounded answers as `UNANSWERABLE`.

---

### 4. 📊 Experimental Results (`data/dev.json` — 200 Questions)

Dataset composition: **86.00%** answerable questions (local corpus + external web facts) and **14.00%** `UNANSWERABLE` traps (28 samples: corrupted strings, unresolved pronouns, missing context).

#### 4.1. Cross-Phase Best Performance by Model

| Phase | Architecture | `qwen2.5:3b` (EM / F1) | `qwen2.5:7b` (EM / F1) | `llama3.1:8b` (EM / F1) | `gemma4:12b` (EM / F1) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1** | No-RAG (*Closed-Book*) | 19.00% / 22.63% | 26.00% / 32.57% | 30.00% / 37.72% | — |
| **P2** | Mono-RAG (`BM25`, `top_k=3`) | 53.00% / 61.62% | 53.50% / 62.21% | 56.00% / 64.15% | — |
| **P2** | Mono-RAG (`Dense`, `top_k=3`) | 53.00% / 60.75% | 55.00% / 61.90% | 57.50% / 64.39% | — |
| **P3** | Hybrid RAG (`RRF`, `top_k=3`) | 54.50% / 63.01% | 53.50% / 63.08% | 58.50% / 65.56% | — |
| **P4** | Agentic RAG (`LangGraph` + Web) | 61.50% / 69.90% | 70.00% / 79.05% | 64.00% / 71.92% | 14.00% / 14.00% |
| **P5** | **All-in-One Verified CRAG** | **68.00% / 73.99%** | **72.00% / 78.24%** | **74.50% / 79.56%** | **81.00% / 86.72%** |

#### 4.2. Full Breakdown on P5 (All-in-One Verified CRAG)

| Model | Global EM | Global F1 | Local F1 | Web F1 | LLM Calls / Q | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5:3b` | 68.00% | 73.99% | 68.86% | 79.91% | 1.05 | 0.532 s |
| `qwen2.5:7b` | 72.00% | 78.24% | 75.58% | 86.46% | 1.05 | 0.746 s |
| `llama3.1:8b` | 74.50% | 79.56% | 77.24% | **90.62%** | **1.03** | 0.792 s |
| **`gemma4:12b`** | **81.00%** | **86.72%** | **84.37%** | 88.54% | 1.06 | 1.533 s |

#### 4.3. P4 Agentic Ablation Highlights (16 Configurations)

* **`qwen2.5:7b` (`zero_shot` + `v1_default`):** Best agentic configuration (**70.00% EM / 79.05% F1**, `0.47` Web/Q, `3.867 s`). Adding `few_shot` examples made the router overly conservative (`0.20` Web/Q), dropping F1 to `70.39%`.
* **`llama3.1:8b` (`zero_shot` + `v2_extractive`):** Fast (`1.817 s`, **64.00% EM / 70.46% F1**) but overly passive with external search (`0.08–0.14` Web/Q).
* **`qwen2.5:3b` (`few_shot` + `v2_extractive`):** Peaked at **61.50% EM / 69.90% F1** (`2.308 s`), constrained by smaller context reasoning capacity.
* **`gemma4:12b` (all variants):** Collapsed to **14.00% EM / 14.00% F1** (`0.00` Web/Q) due to tool-calling template incompatibility in Ollama.

---

### 5. Engineering Bottlenecks & Key Insights

1. **Why Bigger Models Sometimes Fail (`gemma4:12b` in `P4` vs. `P5`):** In `P4`, `gemma4:12b` emitted empty `tool_calls` under Ollama's function-calling template and defaulted to `UNANSWERABLE` on 100% of queries (matching the exact `14.00%` unanswerable rate of `dev.json`). Once `P5` moved routing to the Cross-Encoder and used strict `json_schema` decoding, `gemma4:12b` outperformed every other model by **+6.50% EM**, excelling at complex paraphrases (*"derived its name"* $\leftrightarrow$ *"named after"*).
2. **Prompt Complexity vs. Model Scale (`qwen2.5:3b`):** In `P2`/`P3`, switching from `v1_default` to multi-passage `v2_extractive` caused `qwen2.5:3b` to drop from **53.00% to 40.00% EM** because it copied full clauses instead of minimal spans. Decoupling `verbatim_quote` from `atomic_answer` in `P5` restored precision, pushing the 3B model to **68.00% EM / 73.99% F1**—beating 7B/8B models in `P2` and `P3`.
3. **Deterministic CRAG Beats Multi-Turn Agents for Factual QA:** Replacing LangGraph's multi-turn tool loop (~3.0 LLM calls/question) with a Cross-Encoder-guided CRAG cascade (~1.05 LLM calls/question) cut latency by more than half while eliminating function-calling failures across model families.
4. **Chunk Splits & Surface Formatting:** Neighbor stitching (`_enrich_with_neighbors`) recovered facts split across chunk boundaries, while deterministic cleanup (`clean_surface_artifacts`, `refine_atomic_answer`) stripped redundant units (`65,000 m2` $\to$ `65,000`), leading prepositions (`in 1996` $\to$ `1996`), and formatting artifacts that otherwise penalized Exact Match.

---

### 6. Future Improvements

* **Keyword Query Rewriting for Web Fallback:** Condense long natural-language questions into high-signal entity/attribute search terms before querying `CachedWebSearch`.
* **Query-Type Adaptive Thresholds:** Apply separate confidence thresholds for direct factoid queries (dates, numbers, locations) versus comparative or multi-clause questions.
* **Two-Hop Local Retrieval:** Trigger a secondary local retrieval step using bridge entities extracted from the first passage when answering multi-hop questions.

---

### 7. Installation & Quickstart

```bash
# 1. Create and activate virtual environment (Python 3.11+)
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell (use `source .venv/bin/activate` on Linux/macOS)

# 2. Install dependencies
pip install -r requirements.txt

# 3. Ensure Ollama is running (http://localhost:11434) and pull models
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
ollama pull gemma4:12b

# 4. Run evaluation scripts (outputs saved to results/p1/ .. results/p5/)
python run_eval_p1.py
python run_eval_p2.py
python run_eval_p3.py
python run_eval_p4.py
python run_eval_p5.py
```

---
---

## 🇪🇸 Versión en Español

### 1. Descripción General del Proyecto

Este repositorio implementa y evalúa **cinco arquitecturas incrementales de *Question Answering* (QA) factual (`P1` a `P5`)** ejecutadas íntegramente en local mediante **Ollama**, combinando un corpus documental propio con búsqueda web externa e incorporando un mecanismo estricto de abstención (`UNANSWERABLE`) cuando la pregunta es incoherente, ambigua o carece de respaldo suficiente en las fuentes.

En lugar de construir un único sistema monolítico desde cero, cada fase aísla el impacto real de una técnica concreta: memoria paramétrica, recuperación léxica frente a densa, fusión híbrida por rangos (*Reciprocal Rank Fusion*, RRF), agentes con herramientas en LangGraph y un pipeline determinista de **Corrective RAG (CRAG)** con *re-ranking* neuronal mediante Cross-Encoder, expansión de vecindad documental y verificación literal de citas.

Evaluado sobre cuatro modelos abiertos (`qwen2.5:3b`, `qwen2.5:7b`, `llama3.1:8b` y `gemma4:12b`), el sistema escala desde un suelo base del **17.50% de Global Exact Match** en `P1` (*No-RAG*) hasta alcanzar un **81.00% de Global Exact Match y un 86.72% de Global Token F1** en `P5` (*All-in-One CRAG Verificado*), manteniendo un coste medio de **1.06 llamadas al LLM por pregunta** y una latencia media de **1.533 s**.

---

### 2. Estructura del Repositorio y Descripción de Módulos

```text
hybrid-rag-qa/
├── data/
│   ├── contexts.json                  # Corpus documental local (fragmentos de artículos enciclopédicos)
│   └── dev.json                       # Conjunto de evaluación (200 muestras: contestables + UNANSWERABLE)
├── indexes/                           # Índices persistidos en disco y cachés deterministas
│   ├── bm25_index.pkl                 # Índice léxico BM25 precomputado
│   ├── dense_index.*                  # Embeddings densos y metadatos vectoriales
│   ├── web_cache.json                 # Caché persistente de búsquedas web
│   └── rerank_cache_p5.json           # Caché SHA-256 de puntuaciones del Cross-Encoder
├── results/                           # Predicciones, métricas y gráficas aisladas por fase
│   ├── p1/                            # Resultados y gráfica p1_comparison.png
│   ├── p2/                            # Resultados y gráfica p2_comparison.jpg
│   ├── p3/                            # Resultados y gráfica p3_comparison.png
│   ├── p4/                            # Resultados, trazas agénticas y gráfica p4_comparison.png
│   └── p5/                            # Resultados, diagnósticos CRAG y gráfica p5_comparison.png
├── src/
│   ├── base.py                        # Interfaz abstracta BaseQAPipeline y dataclass Prediction
│   ├── evaluate.py                    # Global EM, Token F1, Abstain P/R/F1, Recall@k y MRR
│   ├── prompts.py                     # Registro centralizado y versionado de prompts (zero-shot y few-shot)
│   ├── retrieval.py                   # Recuperadores BM25Retriever, DenseRetriever e HybridRetriever (RRF)
│   ├── web_search.py                  # Cliente CachedWebSearch con caché JSON en disco
│   └── pipelines/
│       ├── p1_no_rag.py               # Fase 1: Closed-book QA sin acceso a documentos externos
│       ├── p2_mono_rag.py             # Fase 2: Retrieve-then-Read con recuperador único (BM25 / Dense)
│       ├── p3_hybrid_rag.py           # Fase 3: Retrieve-then-Read con fusión híbrida RRF
│       ├── p4_agentic_rag.py          # Fase 4: Grafo agéntico en LangGraph con uso de herramientas
│       └── p5_all_in_one.py           # Fase 5: CRAG + Cross-Encoder + Vecindad + Verificador Quote-First
├── run_eval_p1.py                     # Script de evaluación y visualización para P1
├── run_eval_p2.py                     # Script de evaluación y visualización para P2
├── run_eval_p3.py                     # Script de evaluación y visualización para P3
├── run_eval_p4.py                     # Script de evaluación y visualización para P4
├── run_eval_p5.py                     # Calibración OOF, evaluación y diagnóstico para P5
├── requirements.txt                   # Dependencias del entorno Python
└── README.md
```

#### Módulos Nucleares (`src/`)
* **`src/base.py`:** Define el contrato común `BaseQAPipeline` y la estructura `Prediction` (`question`, `prediction`, `retrieved_ids`, `latency_s`, `input_tokens`, `output_tokens`, `web_calls`), garantizando que las cinco arquitecturas compartan exactamente el mismo evaluador.
* **`src/evaluate.py`:** Normaliza texto (minúsculas, eliminación de puntuación, artículos ingleses `a/an/the` y espacios redundantes) y calcula:
  * **Global EM y Global Token F1:** Evaluados sobre el 100% del dataset (contestables + incontestables). Token F1 (equivalente a ROUGE-1 F1) sustituye a BLEU-4, que colapsa a `0.0` en respuestas factuales atómicas de 1 a 3 palabras.
  * **Local F1, Web F1 y Abstain Precision / Recall / F1:** Desglosa la precisión de extracción local, el rescate web externo y la detección real de preguntas `UNANSWERABLE` (evitando que un modelo que se abstenga en exceso infle sus métricas).
  * **Métricas de Recuperación (`Recall@1`, `Recall@3`, `MRR`):** Evalúa la calidad del ranking frente a `gold_context`.
* **`src/prompts.py`:** Centraliza todas las plantillas de sistema y ejemplos (`PROMPT_REGISTRY`) organizadas por tarea (`no_rag`, `rag_qa`, `agent_decision`, `quote_grounded`), variante (`v1_default`, `v2_verified`, `v2_extractive`, `v2_corrective`) y régimen (`zero_shot` vs. `few_shot`).
* **`src/retrieval.py`:** Implementa recuperación léxica (`BM25Retriever`), búsqueda semántica vectorial (`DenseRetriever`) y fusión por rangos (`HybridRetriever`) mediante **Reciprocal Rank Fusion ($k=60$)**:
  $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{BM25}}(d)} + \frac{1}{k + \text{rank}_{\text{Dense}}(d)}$$
* **`src/web_search.py`:** Encapsula la búsqueda web (`CachedWebSearch`) persistiendo resultados en `indexes/web_cache.json` para que las comparativas entre modelos sean deterministas y reproducibles.
* **`run_eval_p1.py` – `run_eval_p5.py`:** Scripts de evaluación con calentamiento previo (*warmup*), rotación intercalada entre configuraciones para evitar sesgos de orden, liberación explícita de memoria entre modelos (`keep_alive=0` + `gc.collect()`) y generación automática de métricas y gráficas. En `run_eval_p5.py`, además, los umbrales de CRAG se calibran mediante **validación cruzada Out-Of-Fold de $K=5$ particiones** para evitar fuga de datos (*data leakage*).

---

### 3. Evolución Incremental de los Pipelines (`P1` – `P5`)

1. **P1 — No-RAG (`p1_no_rag.py`):**
   * *Diseño:* Inferencia *closed-book* pura (`temperature=0`, esquema `ShortAnswer`) comparando `v1_default` frente a `v2_verified` (verificación paramétrica en 3 pasos).
   * *Conclusión:* Fija el suelo base de conocimiento paramétrico (`17.50%–30.00% EM`) y evidencia altas tasas de alucinación sin contexto externo.

2. **P2 — Mono-RAG (`p2_mono_rag.py`):**
   * *Diseño:* Flujo lineal *Retrieve-then-Read* (`top_k=3`) contrastando recuperación léxica (`BM25`) frente a semántica (`Dense`) con las variantes `v1_default` y `v2_extractive`.
   * *Conclusión:* Aporta el mayor salto individual (+35 a +40 puntos de EM). Sin embargo, `BM25` sufre ante paráfrasis y `Dense` pierde precisión con fechas exactas y nombres propios poco frecuentes.

3. **P3 — Hybrid RAG (`p3_hybrid_rag.py`):**
   * *Diseño:* Recupera un *pool* ampliado de candidatos (`candidate_k = max(top_k * 4, 15)`) con `BM25` y `Dense`, los combina mediante **RRF ($k=60$)** sin problemas de calibración de escalas y entrega `top_k=3` pasajes al LLM.
   * *Conclusión:* Estabiliza la recuperación local (`58.50% EM / 65.56% F1` con `llama3.1:8b`), pero cortar en `top_k=3` sin *reranking* neuronal deja fuera pasajes relevantes situados entre los puestos 5 y 25, y las preguntas externas al corpus local siguen sin respuesta.

4. **P4 — Agentic RAG (`p4_agentic_rag.py`):**
   * *Diseño:* Grafo de estados en **LangGraph** (`StateGraph`, `max_steps=2`) donde `agent_reason` usa *function calling* (`bind_tools`) para decidir entre responder directamente, refinar la búsqueda local (`refine_local_search`) o buscar en Internet (`web_search`), pasando toda la evidencia a un extractor desacoplado (`synthesize_answer`).
   * *Conclusión:* Rescata preguntas de conocimiento externo (`qwen2.5:7b` alcanza **70.00% EM / 79.05% F1**), pero tiene un coste elevado (~3.0 llamadas LLM/pregunta, `2.2–3.9 s`) y depende críticamente del soporte de *tool-calling* de cada modelo.

5. **P5 — All-in-One CRAG Verificado (`p5_all_in_one.py`):**
   * *Diseño:* Sustituye los bucles agénticos multi-turno por una cascada **Corrective RAG (CRAG)** determinista y una única extracción verificada:
     * **Recuperación Híbrida Amplia + Cross-Encoder:** Recupera `top_k=40` candidatos RRF y los reordena con `BAAI/bge-reranker-large`, filtrando duplicados léxicos (`dedup_threshold=0.75`) y cacheando puntuaciones mediante hashes SHA-256 (`indexes/rerank_cache_p5.json`).
     * **Expansión de Vecindad Documental (`_enrich_with_neighbors`):** Une los chunks adyacentes ($c_{i-1}, c_{i+1}$) del mismo artículo en los Top-2 resultados locales, reparando cortes de frontera del *chunking*.
     * **Enrutamiento CRAG *Local-First*:** Combina los *logits* del Cross-Encoder (`t_local_try`), el cruce de entidades propias (`has_entity_overlap`) y pistas temporales recientes (`has_recent_temporal_cue`) para responder en local con **0 llamadas web** cuando hay confianza, activando un rescate híbrido web en cascada solo si la evidencia local no basta o si la extracción local se abstiene.
     * **Extracción *Quote-First* y Verificación Determinista:** Impone el esquema `QuoteGroundedExtraction` mediante `json_schema`, obligando al modelo a extraer primero el ID del pasaje y una cita literal contigua (`verbatim_quote`) antes de generar `atomic_answer`. Un verificador en Python (`_verify_extraction`) comprueba que la cita exista en el pasaje original y descarta cualquier respuesta sin respaldo como `UNANSWERABLE`.

---

### 4. 📊 Resultados Experimentales (`data/dev.json` — 200 Preguntas)

Composición del dataset: **86.00%** de preguntas contestables (corpus local + hechos externos en web) y **14.00%** de preguntas incontestables (`UNANSWERABLE`, 28 muestras: texto corrupto, pronombres sin referente o contexto ausente).

#### 4.1. Mejor Rendimiento por Fase y Modelo

| Fase | Arquitectura | `qwen2.5:3b` (EM / F1) | `qwen2.5:7b` (EM / F1) | `llama3.1:8b` (EM / F1) | `gemma4:12b` (EM / F1) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P1** | No-RAG (*Closed-Book*) | 19.00% / 22.63% | 26.00% / 32.57% | 30.00% / 37.72% | — |
| **P2** | Mono-RAG (`BM25`, `top_k=3`) | 53.00% / 61.62% | 53.50% / 62.21% | 56.00% / 64.15% | — |
| **P2** | Mono-RAG (`Dense`, `top_k=3`) | 53.00% / 60.75% | 55.00% / 61.90% | 57.50% / 64.39% | — |
| **P3** | Hybrid RAG (`RRF`, `top_k=3`) | 54.50% / 63.01% | 53.50% / 63.08% | 58.50% / 65.56% | — |
| **P4** | Agentic RAG (`LangGraph` + Web) | 61.50% / 69.90% | 70.00% / 79.05% | 64.00% / 71.92% | 14.00% / 14.00% |
| **P5** | **All-in-One CRAG Verificado** | **68.00% / 73.99%** | **72.00% / 78.24%** | **74.50% / 79.56%** | **81.00% / 86.72%** |

#### 4.2. Desglose Completo en P5 (All-in-One CRAG Verificado)

| Modelo | Global EM | Global F1 | Local F1 | Web F1 | Llamadas LLM / Q | Latencia Media |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5:3b` | 68.00% | 73.99% | 68.86% | 79.91% | 1.05 | 0.532 s |
| `qwen2.5:7b` | 72.00% | 78.24% | 75.58% | 86.46% | 1.05 | 0.746 s |
| `llama3.1:8b` | 74.50% | 79.56% | 77.24% | **90.62%** | **1.03** | 0.792 s |
| **`gemma4:12b`** | **81.00%** | **86.72%** | **84.37%** | 88.54% | 1.06 | 1.533 s |

#### 4.3. Resultados Destacados de la Ablación en P4 (16 Configuraciones)

* **`qwen2.5:7b` (`zero_shot` + `v1_default`):** Mejor configuración agéntica (**70.00% EM / 79.05% F1**, `0.47` Web/Q, `3.867 s`). Al añadir ejemplos `few_shot`, el enrutador se volvió excesivamente conservador (`0.20` Web/Q), cayendo a `70.39%` F1.
* **`llama3.1:8b` (`zero_shot` + `v2_extractive`):** Rápido (`1.817 s`, **64.00% EM / 70.46% F1**) pero demasiado pasivo con la búsqueda externa (`0.08–0.14` Web/Q).
* **`qwen2.5:3b` (`few_shot` + `v2_extractive`):** Alcanzó **61.50% EM / 69.90% F1** (`2.308 s`), limitado por su capacidad de razonamiento sobre múltiples pasajes.
* **`gemma4:12b` (todas las variantes):** Colapsó al **14.00% EM / 14.00% F1** (`0.00` Web/Q) por incompatibilidad con la plantilla de *function calling* en Ollama.

---

### 5. Problemas Detectados y Lecciones Técnicas

1. **Por qué modelos más grandes fallan en ciertas arquitecturas (`gemma4:12b` en `P4` vs. `P5`):** En `P4`, `gemma4:12b` devolvía `tool_calls` vacíos bajo la plantilla de herramientas de Ollama y acababa emitiendo `UNANSWERABLE` en el 100% de las preguntas (coincidiendo exactamente con el `14.00%` de muestras incontestables del dataset). Al trasladar el enrutamiento al Cross-Encoder en `P5` y usar `json_schema` estricto, `gemma4:12b` superó a todos los demás modelos por **+6.50% EM**, destacando en paráfrasis complejas (*"derived its name"* $\leftrightarrow$ *"named after"*).
2. **Complejidad del prompt frente a escala del modelo (`qwen2.5:3b`):** En `P2`/`P3`, pasar de `v1_default` al prompt extractivo multi-pasaje `v2_extractive` hizo caer a `qwen2.5:3b` de **53.00% a 40.00% EM** porque tendía a copiar cláusulas completas en lugar de *spans* cortos. Separar `verbatim_quote` de `atomic_answer` en `P5` devolvió el control al modelo de 3B, llevándolo hasta **68.00% EM / 73.99% F1** (por encima de modelos de 7B/8B en `P2` y `P3`).
3. **CRAG determinista frente a agentes multi-turno en QA factual:** Sustituir el bucle de herramientas de LangGraph (~3.0 llamadas LLM/pregunta) por una cascada CRAG gobernada por Cross-Encoder (~1.05 llamadas LLM/pregunta) redujo la latencia a menos de la mitad y eliminó los fallos de compatibilidad de *tool-calling*.
4. **Cortes de frontera entre chunks y ruido superficial:** La expansión de vecindad (`_enrich_with_neighbors`) recuperó datos partidos entre chunks adyacentes, mientras que el postprocesado determinista (`clean_surface_artifacts`, `refine_atomic_answer`) eliminó unidades redundantes (`65,000 m2` $\to$ `65,000`), preposiciones iniciales (`in 1996` $\to$ `1996`) y llaves residuales que penalizaban el Exact Match.

---

### 6. Posibles Mejoras Futuras

* **Reescritura de consultas web (*Query Rewriting*):** Condensar preguntas largas en palabras clave de entidad y atributo antes de consultar `CachedWebSearch`.
* **Umbrales adaptativos por tipo de pregunta:** Aplicar umbrales diferenciados para preguntas directas (fechas, cifras, lugares) frente a preguntas comparativas o multi-cláusula.
* **Recuperación local en dos saltos (*Multi-Hop*):** Permitir una segunda búsqueda local usando entidades puente extraídas del primer pasaje cuando la pregunta requiera cruzar información de dos artículos distintos.

---

### 7. Instalación y Guía de Uso

```bash
# 1. Crear y activar el entorno virtual (Python 3.11+)
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell (usar `source .venv/bin/activate` en Linux/macOS)

# 2. Instalar dependencias
pip install -r requirements.txt

# 3. Asegurar que Ollama está activo (http://localhost:11434) y descargar los modelos
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
ollama pull gemma4:12b

# 4. Ejecutar los scripts de evaluación (salidas guardadas en results/p1/ .. results/p5/)
python run_eval_p1.py
python run_eval_p2.py
python run_eval_p3.py
python run_eval_p4.py
python run_eval_p5.py
```

---

### 📚 References

1. **Lewis et al. (2020).** *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS '20.
2. **Cormack et al. (2009).** *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR '09.
3. **Yan et al. (2024).** *Corrective Retrieval Augmented Generation (CRAG).* arXiv:2401.15884.