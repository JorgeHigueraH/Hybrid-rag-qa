# Sistema de Question Answering Factual: Evolución Incremental de No-RAG a Agentic RAG

> **Estado del documento:** Borrador de trabajo (pendiente de incorporar las métricas definitivas de P1, P3 y P4 y el análisis final sobre `test.json`).

## 1. Descripción del Proyecto

Este repositorio implementa y evalúa de forma incremental cuatro arquitecturas de *Question Answering* (QA) factual con capacidad de abstención (`UNANSWERABLE`) sobre modelos de lenguaje ejecutados en local mediante **Ollama** (`qwen2.5:3b`, `qwen2.5:7b` y `llama3.1:8b`).

El objetivo de la práctica es aislar el impacto de cada componente —memoria paramétrica, recuperación léxica/densa, fusión híbrida y orquestación agéntica con búsqueda externa— manteniendo constantes el dataset de evaluación, las restricciones de salida estructurada (`Pydantic`) y el protocolo de medición.

---

## 2. Estructura del Repositorio

```text
hybrid-rag-qa/
├── data/
│   ├── contexts.json              # Corpus documental local para indexación
│   └── dev.json                   # Conjunto de validación (preguntas, respuestas y contextos oro)
├── indexes/                       # Índices persistidos en disco (BM25, Dense y web_cache.json)
├── results/                       # Salidas experimentales aisladas por enfoque (no versionadas en Git)
│   ├── p1/                        # Predicciones, métricas y gráfica de No-RAG
│   ├── p2/                        # Predicciones, métricas y gráfica de Mono-RAG
│   ├── p3/                        # Predicciones, métricas y gráfica de Hybrid RAG
│   └── p4/                        # Predicciones, trazas de trayectoria, métricas y gráfica de Agentic RAG
├── src/
│   ├── base.py                    # Clases base (BaseQAPipeline y dataclass Prediction)
│   ├── evaluate.py                # Cálculo de EM, Token F1, abstenciones y métricas de recuperación
│   ├── prompts.py                 # Registro centralizado de prompts (no_rag, rag_qa, agent_decision)
│   ├── retrieval.py               # Implementación de BM25Retriever, DenseRetriever e HybridRetriever (RRF)
│   ├── web_search.py              # Cliente de búsqueda web con caché persistente (CachedWebSearch)
│   └── pipelines/
│       ├── p1_no_rag.py           # Enfoque 1: Closed-book QA sin contexto externo
│       ├── p2_mono_rag.py         # Enfoque 2: Retrieve-then-Read con recuperador único (BM25 o Dense)
│       ├── p3_hybrid_rag.py       # Enfoque 3: Retrieve-then-Read con fusión híbrida RRF
│       └── p4_agentic_rag.py      # Enfoque 4: Grafo agéntico en LangGraph con herramientas y verificación
├── run_eval_p1.py                 # Script de evaluación y visualización para P1
├── run_eval_p2.py                 # Script de evaluación y visualización para P2
├── run_eval_p3.py                 # Script de evaluación y visualización para P3
├── run_eval_p4.py                 # Script de evaluación y visualización para P4
└── README.md
```

---

## 3. Requisitos e Instalación

### 3.1. Entorno Python
Requiere **Python 3.11+**. Para instalar las dependencias en un entorno virtual:

```bash
python -m venv .venv
# En Windows (PowerShell):
.venv\Scripts\Activate.ps1
# En Linux/macOS:
source .venv/bin/activate

pip install langchain-core langchain-ollama langgraph pydantic rank-bm25 sentence-transformers numpy ddgs matplotlib tqdm
```

### 3.2. Servidor Local Ollama y Modelos
Asegúrate de tener **Ollama** en ejecución (`http://localhost:11434`) y descarga los tres modelos evaluados en la comparativa:

```bash
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
```

---

## 4. Arquitectura de los Enfoques (P1 – P4)

Todos los pipelines comparten decodificación determinista (`temperature=0`) y salida estructurada forzada mediante `with_structured_output` (esquemas `ShortAnswer` / `GroundedAnswer`) para garantizar respuestas atómicas o la etiqueta exacta `UNANSWERABLE`.

1. **P1 — No-RAG (`src/pipelines/p1_no_rag.py`):**
   * *Baseline* sin acceso a documentos externos ni herramientas. El modelo responde exclusivamente desde su memoria paramétrica bajo configuraciones `zero_shot` y `few_shot` (`v1_default` y `v2_verified`).
2. **P2 — Mono-RAG (`src/pipelines/p2_mono_rag.py`):**
   * Flujo lineal *Retrieve-then-Read* (`top_k=3`) evaluando por separado dos paradigmas de recuperación local:
     * **Sparse (`BM25Retriever`):** Coincidencia léxica exacta.
     * **Dense (`DenseRetriever`):** Similitud semántica mediante *embeddings* densos.
3. **P3 — Hybrid RAG (`src/pipelines/p3_hybrid_rag.py`):**
   * Combina ambas señales (`BM25` + `Dense`) sobre un *pool* ampliado de candidatos (`candidate_k = max(top_k * 4, 15)`) mediante **Reciprocal Rank Fusion (RRF, k=60)**, evitando problemas de calibración entre escalas distintas y entregando al lector el `top_k=3` fusionado.
4. **P4 — Agentic RAG (`src/pipelines/p4_agentic_rag.py`):**
   * Grafo con estado (`StateGraph`) implementado en **LangGraph** con límite estricto de iteraciones (`max_steps=2`):
     * `local_retrieve`: Recupera evidencia inicial con `HybridRetriever`.
     * `agent_reason`: Evalúa si la pregunta es contestable y si el contexto local es suficiente; si falta información, invoca herramientas (`refine_local_search` o `web_search` respaldada por `indexes/web_cache.json`).
     * `synthesize_answer`: Nodo final desacoplado que extrae el *span* exacto a partir de toda la evidencia acumulada (local + web) o emite `UNANSWERABLE`.

---

## 5. Ejecución y Reproducibilidad

Cada enfoque dispone de su propio punto de entrada independiente. Todos los scripts realizan calentamiento (*warmup*), evaluación intercalada rotativa (para eliminar sesgos de orden o caché), liberación explícita de VRAM entre modelos (`keep_alive=0`) y generación automática de gráficas comparativas:

```bash
# Ejecutar evaluación P1 (No-RAG) -> genera outputs en results/p1/
python run_eval_p1.py

# Ejecutar evaluación P2 (Mono-RAG: BM25 y Dense) -> genera outputs en results/p2/
python run_eval_p2.py

# Ejecutar evaluación P3 (Hybrid RAG: RRF) -> genera outputs en results/p3/
python run_eval_p3.py

# Ejecutar evaluación P4 (Agentic RAG: LangGraph + Web) -> genera outputs en results/p4/
python run_eval_p4.py
```

Cada ejecución guarda en su subcarpeta `results/pX/`:
* `*_preds.json`: Predicción por pregunta, IDs recuperados, latencia, consumo de tokens, `gold_answer`, `gold_context` y, en **P4**, la traza completa de nodos y herramientas (`trajectory`, `llm_calls`, `web_calls`).
* `*_metrics.json`: Métricas agregadas de la configuración.
* `pX_comparison.png`: Gráfica de compromiso precisión (`Global EM` / `Global F1`) frente a latencia media por pregunta.

---

## 6. Protocolo de Evaluación y Métricas

* **Global Exact Match (EM) y Global Token F1:** Precisión global sobre el conjunto completo (preguntas contestables + incontestables).
* **Desglose Contestables vs. Abstención:** Separación entre capacidad real de extracción (`Answerable EM/F1`) y detección de preguntas sin soporte (`Abstain Precision/Recall/F1` sobre `UNANSWERABLE`) para evitar que un exceso de abstenciones infle artificialmente el EM global.
* **Calidad de Recuperación:** `Recall@k` y `MRR` comparando `retrieved_ids` contra `gold_context`.
* **Coste Computacional y Trazabilidad:** Latencia media *end-to-end* (s), tokens medios de entrada/salida, número medio de llamadas al LLM (`LLM/Q`) y búsquedas web (`Web/Q`).

---

## 7. Resumen de Resultados (Borrador)

| Enfoque | Mejor Configuración | Modelo | Global EM | Global F1 | Latencia Media |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **P1 (No-RAG)** | `[COMPLETAR: modo / variante]` | `[COMPLETAR]` | `[--.--%]` | `[--.--%]` | `[0.---s]` |
| **P2 (Mono-RAG)** | `dense` + `few_shot` (`v1_default`) | `llama3.1:8b` | **57.50%** | **64.39%** | **0.364s** |
| **P3 (Hybrid RAG)** | `rrf` + `[COMPLETAR]` | `[COMPLETAR]` | `[--.--%]` | `[--.--%]` | `[0.---s]` |
| **P4 (Agentic RAG)** | `langgraph` + `[COMPLETAR]` | `[COMPLETAR]` | `[--.--%]` | `[--.--%]` | `[0.---s]` |

### Hallazgos preliminares (P2)
* **Recuperación:** `DenseRetriever` supera consistentemente a `BM25Retriever` en los modelos de 7B–8B tanto en precisión como en latencia (~30–40 ms más rápido por consulta).
* **Sensibilidad al prompt según escala:** `v1_default` supera a `v2_extractive` en `qwen2.5:3b` y `7b` porque el prompt extractivo multi-pasaje provoca que los modelos más pequeños copien frases largas (~20 tokens de salida frente a ~12), penalizando el Exact Match; `llama3.1:8b` es el único que mantiene un rendimiento sólido con ambas variantes.
* **Impacto de *Few-Shot*:** Mejora +1.0% a +1.5% el EM en modelos de 7B–8B, mientras que degrada ligeramente a `qwen2.5:3b` por saturación de contexto.

---

## 8. Trabajo Pendiente antes de la Entrega Definitiva

* [ ] Completar la tabla de la Sección 7 con las métricas finales de P1, P3 y P4.
* [ ] Analizar las trayectorias de `results/p4/*_preds.json` para cuantificar cuántas preguntas rescata `web_search` frente a cuántas alucinaciones introduce en preguntas `UNANSWERABLE`.
* [ ] Seleccionar la configuración óptima en `dev.json` y ejecutar la evaluación final sobre `test.json`.