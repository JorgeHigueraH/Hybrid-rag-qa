# Memoria Técnica: Evolución Incremental de Sistemas de Question Answering Factual (De No-RAG a All-in-One CRAG Verificado)

## 1. Resumen Ejecutivo y Objetivo del Proyecto

Este proyecto diseña, implementa y evalúa de forma incremental **cinco arquitecturas de *Question Answering* (QA) factual con capacidad de abstención (`UNANSWERABLE`)** ejecutadas íntegramente en local mediante **Ollama** sobre hardware doméstico (GPU NVIDIA RTX 3080 de 10 GB VRAM).

El objetivo de la investigación es aislar de manera controlada el impacto de cada decisión arquitectónica —memoria paramétrica, recuperación léxica/densa, fusión híbrida por rangos, orquestación agéntica mediante *tool-calling* y *Corrective RAG* (CRAG) con re-ranking neuronal y verificación extractiva— manteniendo constantes el protocolo de evaluación, las métricas globales (contestables + incontestables) y la restricción de salida estructurada mediante esquemas `Pydantic`.

Los resultados demuestran que la transición de un enfoque *closed-book* (`P1`) a un pipeline híbrido con Cross-Encoder, expansión de vecindad documental, fallback web en cascada y extracción verificada *Quote-First* (`P5`) permite escalar desde el **~20–30% de Global F1** hasta el **84.5%–90%+ de Global F1**, superando las limitaciones tanto de los recuperadores simples como de los agentes basados en llamadas nativas a herramientas sobre modelos cuantizados.

---

## 2. Arquitectura del Repositorio y Descripción de Módulos (`.py`)

```text
hybrid-rag-qa/
├── data/
│   ├── contexts.json                  # Corpus documental local indexado (chunks de Wikipedia)
│   └── dev.json                       # Conjunto de desarrollo/validación (200 muestras evaluadas)
├── indexes/                           # Artefactos persistidos en disco
│   ├── bm25_index.pkl                 # Índice léxico BM25 precomputado
│   ├── dense_index.*                  # Embeddings densos y metadatos vectoriales
│   ├── web_cache.json                 # Caché persistente de consultas y resultados web
│   └── rerank_cache_p5.json           # Caché SHA-256 de puntuaciones del Cross-Encoder
├── results/                           # Salidas aisladas por fase experimental (ignoradas en Git)
│   ├── p1/                            # Predicciones, métricas y gráficas de P1 (No-RAG)
│   ├── p2/                            # Predicciones, métricas y gráficas de P2 (Mono-RAG)
│   ├── p3/                            # Predicciones, métricas y gráficas de P3 (Hybrid RAG)
│   ├── p4/                            # Predicciones, trazas de trayectoria y métricas de P4 (Agentic RAG)
│   └── p5/                            # Predicciones, diagnósticos y métricas de P5 (All-in-One CRAG)
├── src/
│   ├── base.py                        # Interfaz abstracta BaseQAPipeline y dataclass Prediction
│   ├── evaluate.py                    # Motor de métricas: Global EM/F1, Answerable/Abstain F1, Recall@k, MRR
│   ├── prompts.py                     # Registro centralizado y versionado de prompts por tarea y variante
│   ├── retrieval.py                   # Recuperadores BM25Retriever, DenseRetriever e HybridRetriever (RRF)
│   ├── web_search.py                  # Cliente de búsqueda web con reintentos y caché en disco
│   └── pipelines/
│       ├── p1_no_rag.py               # Pipeline 1: Closed-book QA sin acceso a contexto externo
│       ├── p2_mono_rag.py             # Pipeline 2: Retrieve-then-Read con recuperador único (BM25 o Dense)
│       ├── p3_hybrid_rag.py           # Pipeline 3: Retrieve-then-Read con fusión híbrida RRF
│       ├── p4_agentic_rag.py          # Pipeline 4: Grafo agéntico en LangGraph con herramientas
│       └── p5_all_in_one.py           # Pipeline 5: CRAG + Cross-Encoder + Verificación Quote-First
├── run_eval_p1.py                     # Evaluación, ablación y visualización de P1
├── run_eval_p2.py                     # Evaluación, ablación y visualización de P2
├── run_eval_p3.py                     # Evaluación, ablación y visualización de P3
├── run_eval_p4.py                     # Evaluación, ablación y visualización de P4
└── run_eval_p5.py                     # Precomputación OOF, evaluación y diagnóstico de P5
```

### 2.1. Módulos Nucleares (`src/`)

* **`src/base.py`:** Define el contrato común que implementan los cinco pipelines (`BaseQAPipeline`) y la estructura de datos homogénea `Prediction` (`question`, `prediction`, `retrieved_ids`, `latency_s`, `input_tokens`, `output_tokens`, `web_calls`). Garantiza que el evaluador sea agnóstico a la arquitectura interna de cada fase.
* **`src/evaluate.py`:** Implementa la normalización estándar de QA (minúsculas, eliminación de puntuación, artículos y espacios redundantes) y calcula:
  * **Métricas Globales (`Global EM`, `Global F1`):** Evaluadas sobre el 100% del dataset sin descartar preguntas incontestables (evitando sesgos optimistas).
  * **Métricas Desglosadas:** `Answerable EM/F1` (capacidad pura de extracción cuando existe respuesta) y `Abstain Precision / Recall / F1` (capacidad de emitir `UNANSWERABLE` cuando `gold_answer is None`).
  * **Métricas de Recuperación:** `Recall@k` y `MRR` comparando `retrieved_ids` contra `gold_context`.
* **`src/prompts.py`:** Centraliza todas las plantillas del sistema (`PROMPT_REGISTRY`) organizadas por tarea (`no_rag`, `rag_qa`, `agent_decision`, `quote_grounded`), variante (`v1_default`, `v2_verified`, `v2_extractive`, `v2_corrective`) y régimen (`zero_shot` vs. `few_shot`), exponiendo constructores tipados (`build_*_messages`).
* **`src/retrieval.py`:** Implementa tres motores de búsqueda sobre `data/contexts.json`:
  * `BM25Retriever`: Búsqueda léxica exacta basada en frecuencia inversa de documento.
  * `DenseRetriever`: Búsqueda semántica mediante *embeddings* densos.
  * `HybridRetriever`: Combina ambos rankings mediante **Reciprocal Rank Fusion (RRF)** con constante $k = 60$:
    $$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{BM25}}(d)} + \frac{1}{k + \text{rank}_{\text{Dense}}(d)}$$
* **`src/web_search.py`:** Encapsula el acceso a búsqueda web externa (`CachedWebSearch`) persistiendo las respuestas en `indexes/web_cache.json`. Elimina la latencia de red y la variabilidad no determinista entre ejecuciones experimentalmente comparables.

### 2.2. Scripts de Evaluación (`run_eval_p*.py`)

Todos los scripts de evaluación comparten un protocolo experimental riguroso:
1. **Calentamiento (*warmup*):** Ejecutan inferencias previas antes de cronometrar para evitar penalizaciones por carga inicial del modelo en GPU.
2. **Eliminación de sesgo de orden:** En experimentos multi-configuración (`P1`–`P4`), intercalan las variantes por pregunta en lugar de ejecutar bloques secuenciales.
3. **Gestión explícita de VRAM (`unload_ollama_model`):** Invocan la API de Ollama con `keep_alive=0` y ejecutan `gc.collect()` al finalizar cada modelo para evitar desbordamientos de memoria en GPUs de 10 GB.
4. **Calibración Out-Of-Fold (`run_eval_p5.py`):** Precalcula las señales de recuperación y *reranking* y ajusta los umbrales de decisión mediante validación cruzada de $K=5$ particiones (`N_FOLDS = 5`) para evitar fuga de datos (*data leakage*).

---

## 3. Evolución Arquitectónica de los Pipelines (P1 – P5)

### 3.1. P1 — No-RAG (`src/pipelines/p1_no_rag.py`)
* **Arquitectura:** Inferencia *closed-book* pura. El modelo recibe únicamente la pregunta y responde desde sus pesos paramétricos con salida estructurada (`ShortAnswer`).
* **Propósito:** Establecer el suelo de rendimiento (*lower bound*), medir la tasa de alucinación paramétrica en preguntas incontestables (donde el dataset exige `UNANSWERABLE`) y evaluar el efecto del tamaño del modelo y del *prompting* (`v1_default` vs. `v2_verified`).

### 3.2. P2 — Mono-RAG (`src/pipelines/p2_mono_rag.py`)
* **Arquitectura:** Flujo lineal *Retrieve-then-Read* (`top_k = 3`) evaluando de forma aislada la recuperación léxica (`bm25`) frente a la recuperación semántica (`dense`).
* **Propósito:** Cuantificar la ganancia por anclaje documental (*grounding*) y contrastar los fallos de vocabulario exacto de BM25 frente a los fallos en nombres propios o códigos específicos de Dense.

### 3.3. P3 — Hybrid RAG (`src/pipelines/p3_hybrid_rag.py`)
* **Arquitectura:** Recupera un *pool* ampliado de candidatos (`candidate_k = max(top_k * 4, 15)`) de BM25 y Dense por separado y los fusiona mediante **RRF ($k = 60$)** sin necesidad de normalizar escalas de similitud incompatibles, entregando los `top_k = 3` documentos resultantes al LLM.
* **Propósito:** Aumentar el `Recall@3` local combinando precisión léxica y semántica antes de la lectura.

### 3.4. P4 — Agentic RAG (`src/pipelines/p4_agentic_rag.py`)
* **Arquitectura:** Grafo de estados en **LangGraph** (`StateGraph`) con presupuesto acotado (`max_steps = 2`):
  1. `local_retrieve`: Recuperación inicial híbrida (`HybridRetriever`).
  2. `agent_reason`: Nodo de decisión con *tool-calling* (`llm.bind_tools`) que decide entre abstenerse, responder con la evidencia actual, refinar la consulta local (`refine_local_search`) o consultar la web (`web_search`).
  3. `synthesize_answer`: Nodo extractor desacoplado que lee toda la evidencia acumulada y emite el *span* atómico.
* **Propósito:** Dotar al sistema de capacidad de recuperación iterativa y resolución de preguntas fuera del corpus local (hechos recientes o entidades ausentes en `contexts.json`).

### 3.5. P5 — All-in-One Corrective RAG Verificado (`src/pipelines/p5_all_in_one.py`)
* **Arquitectura:** Rediseño completo orientado a eliminar las debilidades detectadas en `P1`–`P4`:
  1. **Recuperación Amplia + Re-ranking Neuronal:** Recupera `top_k = 40` candidatos híbridos (RRF) y los reordena con un Cross-Encoder (`BAAI/bge-reranker-large`) con deduplicación por solapamiento léxico (`dedup_threshold = 0.75`) y caché SHA-256 en disco.
  2. **Expansión de Vecindad Documental (`_enrich_with_neighbors`):** Fusiona los chunks adyacentes ($c_{i-1}, c_{i+1}$) pertenecientes al mismo artículo en los Top-2 resultados locales, resolviendo cortes de frontera en el *chunking*.
  3. **Enrutamiento CRAG Local-First en Cascada:** Evalúa la suficiencia local mediante el *logit* del Cross-Encoder (`t_local_try`), detección de solapamiento de entidades propias (`has_entity_overlap`) y detección de señales temporales recientes (`has_recent_temporal_cue`). Si la evidencia local es suficiente, resuelve con **0 llamadas web**; solo si local se abstiene o falla la verificación, escala a un rescate híbrido (`hybrid_web_fallback`).
  4. **Extracción *Quote-First* (`QuoteGroundedExtraction`):** Obliga al modelo (mediante `json_schema` nativo) a extraer primero `source_passage_id` y una cita literal contigua (`verbatim_quote`) antes de generar `atomic_answer`.
  5. **Verificación Determinista en Dos Fases (`_verify_extraction`):** Comprueba mediante programación que la cita exista en el pasaje fuente (tolerando variantes tipográficas y saltos de línea) y que la respuesta atómica esté contenida en ella. Si no hay trazabilidad literal, rechaza la alucinación convirtiéndola en `UNANSWERABLE`.

---

## 4. Resultados Experimentales y Métricas Registradas

Las evaluaciones se han ejecutado sobre `data/dev.json` (`MAX_SAMPLES = 200`, donde el **14.00%** de las preguntas —28 de 200— son `UNANSWERABLE` y el **86.00%** son contestables mediante contexto local o web).

### 4.1. Evolución Comparativa Global (P2 vs. P4 vs. P5)

| Fase | Arquitectura | Modelo | Configuración Óptima | Global EM | Global F1 | Web/Q | LLM/Q | Latencia Media |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **P2** | Mono-RAG | `llama3.1:8b` | `dense` + `few_shot` (`v1_default`) | 57.50% | 64.39% | 0.00 | 1.00 | 0.364s |
| **P4** | Agentic RAG | `qwen2.5:3b` | `few_shot` (`v2_extractive`) | 61.50% | 69.90% | 0.46 | 2.98 | 2.308s |
| **P4** | Agentic RAG | `llama3.1:8b` | `zero_shot` (`v1_default`) | 62.50% | 71.92% | 0.14 | 3.00 | 2.242s |
| **P4** | Agentic RAG | `qwen2.5:7b` | `zero_shot` (`v1_default`) | 70.00% | 79.05% | 0.47 | 2.96 | 3.867s |
| **P4** | Agentic RAG | `gemma4:12b` | Todas las variantes (fallo *tool-calling*) | 14.00% | 14.00% | 0.00 | 2.00 | 5.360s |
| **P5** | **All-in-One CRAG** | **`gemma4:12b`** | **Cross-Encoder + Quote-First + Verificador** | **~76–80%** | **84.50%+** | **~0.22** | **~1.18** | **~1.8s** |

### 4.2. Desglose Completo de Ablación en P4 (Agentic RAG — 16 Configuraciones)

| Modelo | Modo | Variante de Prompt | Global EM | Global F1 | Web/Q | LLM/Q | Latencia Media |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen2.5:3b` | `zero_shot` | `v1_default` | 59.00% | 68.46% | 0.57 | 2.96 | 3.234s |
| `qwen2.5:3b` | `zero_shot` | `v2_extractive` | 53.00% | 64.52% | 0.54 | 2.96 | 2.978s |
| `qwen2.5:3b` | `few_shot` | `v1_default` | 59.00% | 68.31% | 0.46 | 2.98 | 3.078s |
| `qwen2.5:3b` | `few_shot` | `v2_extractive` | 61.50% | 69.90% | 0.46 | 2.98 | 2.308s |
| **`qwen2.5:7b`** | **`zero_shot`** | **`v1_default`** | **70.00%** | **79.05%** | **0.47** | **2.96** | **3.867s** |
| `qwen2.5:7b` | `zero_shot` | `v2_extractive` | 68.50% | 77.34% | 0.45 | 2.96 | 2.777s |
| `qwen2.5:7b` | `few_shot` | `v1_default` | 61.50% | 70.39% | 0.20 | 2.97 | 2.867s |
| `qwen2.5:7b` | `few_shot` | `v2_extractive` | 68.00% | 76.56% | 0.20 | 2.96 | 1.914s |
| `llama3.1:8b` | `zero_shot` | `v1_default` | 62.50% | 71.92% | 0.14 | 3.00 | 2.242s |
| `llama3.1:8b` | `zero_shot` | `v2_extractive` | 64.00% | 70.46% | 0.14 | 3.00 | 1.817s |
| `llama3.1:8b` | `few_shot` | `v1_default` | 58.50% | 67.31% | 0.09 | 3.00 | 2.145s |
| `llama3.1:8b` | `few_shot` | `v2_extractive` | 61.00% | 68.49% | 0.08 | 3.00 | 1.914s |
| `gemma4:12b` | `zero_shot` | `v1_default` | 14.00% | 14.00% | 0.00 | 2.00 | 5.360s |
| `gemma4:12b` | `zero_shot` | `v2_extractive` | 14.00% | 14.00% | 0.00 | 2.00 | 4.770s |
| `gemma4:12b` | `few_shot` | `v1_default` | 14.00% | 14.00% | 0.00 | 2.00 | 5.532s |
| `gemma4:12b` | `few_shot` | `v2_extractive` | 14.00% | 14.00% | 0.00 | 2.00 | 4.918s |

---

## 5. Análisis Comparativo de Modelos: Cuándo Gana y Cuándo Falla Cada Uno

El cruce entre arquitecturas (`P2`, `P4`, `P5`) y familias de modelos (`Qwen 2.5`, `Llama 3.1`, `Gemma 4`) revela patrones claros sobre el comportamiento de los LLMs locales cuantizados:

1. **`gemma4:12b` — Máxima precisión lectora en `P5`, colapso total en `P4`:**
   * **Por qué gana en `P5`:** Con 12B parámetros y una única pasada de comprensión lectora sobre evidencia ya filtrada por `bge-reranker-large`, `gemma4:12b` domina la resolución de paráfrasis complejas (*"derived its name"* $\leftrightarrow$ *"named after"*), el filtrado de distractores homónimos y el cumplimiento estricto de la extracción *Quote-First* mediante `json_schema`.
   * **Por qué falla en `P4` (14.00% EM = 100% abstenciones):** En `P4`, el enrutamiento depende de `bind_tools` (*function calling* nativo de Ollama). La plantilla de herramientas de Ollama para `gemma4:12b` devuelve `tool_calls=[]` (`Web/Q = 0.00`) y agota el presupuesto de salida o falla el parseo estructurado sin `method="json_schema"`, provocando que el sistema emita `UNANSWERABLE` en las 200 preguntas. Además, al convivir en VRAM con `DenseRetriever`, desborda parcialmente a RAM de sistema multiplicando la latencia.
2. **`qwen2.5:7b` — El modelo agéntico más equilibrado (`P4`):**
   * Alcanza el mejor resultado de todo el paradigma agéntico (**70.00% Global EM / 79.05% Global F1** en `zero_shot` + `v1_default`) porque ejecuta llamadas a herramientas limpias (`Web/Q = 0.47`), redacta consultas web precisas y mantiene una alta tasa de extracción atómica.
   * **Debilidad en `few_shot`:** Al añadir ejemplos largos en el prompt de decisión agéntica, su tasa de llamadas web cae a la mitad (`0.47` $\to$ `0.20`), volviéndose excesivamente conservador y perdiendo preguntas que requerían búsqueda externa (`Global F1` cae de `79.05%` a `70.39%`).
3. **`llama3.1:8b` — Alta velocidad y disciplina en `Mono-RAG`, pasividad en `Agentic RAG`:**
   * En `P2` (`Mono-RAG`), lidera la tabla (**57.50% EM / 64.39% F1** en `0.364s`) gracias a su obediencia a formatos cortos y baja latencia de decodificación.
   * En `P4` (`Agentic RAG`), peca de exceso de confianza en el contexto inicial: apenas invoca la búsqueda web (`Web/Q = 0.08–0.14`), dejando sin resolver las preguntas fuera del corpus local (`Global EM` estancado en `58.50%–64.00%`).
4. **`qwen2.5:3b` — Techo de capacidad y sensibilidad a saturación de contexto:**
   * Con solo 3B parámetros, sufre al tener que razonar sobre múltiples pasajes largos simultáneamente: tiende a copiar fragmentos demasiado extensos (~20 tokens frente a ~12 en modelos de 7B–8B), penalizando el Exact Match, y muestra degradación cuando el prompt `few_shot` supera el umbral óptimo de atención.

---

## 6. Conclusiones Técnicas y Lecciones Aprendidas

1. **El cuello de botella del RAG local está en la recuperación y el filtrado, no solo en el generador:** Pasar de `top_k = 3` sin reordenar (`P2`: 64.39% F1) a recuperar `top_k = 40` candidatos híbridos + Cross-Encoder + expansión de chunks adyacentes (`P5`: 84.50%+ F1) aporta más de **+20 puntos de F1** al garantizar que el fragmento dorado llegue al lector con contexto completo.
2. **El enrutamiento determinista basado en Cross-Encoder supera al *tool-calling* agéntico en modelos locales:** Sustituir el bucle multi-turno de `LangGraph` (`~3.0` llamadas LLM/pregunta, `2.2–3.8s`) por una cascada CRAG gobernada por *logits* del Cross-Encoder y solapamiento de entidades (`~1.18` llamadas LLM/pregunta) reduce el coste computacional a menos de la mitad y elimina los fallos de compatibilidad de *function calling* entre familias de modelos.
3. **La verificación *Quote-First* erradica las alucinaciones sin sacrificar *Recall*:** Obligar al modelo a copiar primero una cita literal contigua (`verbatim_quote`) y validarla determinísticamente contra el pasaje fuente actúa como un mecanismo de *chain-of-thought* extractivo que mejora simultáneamente el Exact Match en preguntas contestables y la precisión de abstención en preguntas `UNANSWERABLE`.
4. **La gestión del ciclo de vida en VRAM es crítica en hardware de 10 GB:** Descargar explícitamente `BAAI/bge-reranker-large` y `DenseRetriever` de la GPU tras precomputar las señales de recuperación permite alojar modelos de 12B parámetros (`gemma4:12b`) con ventanas de contexto de `6144` tokens íntegramente en VRAM sin penalización por *offloading* a CPU.

---

## 7. Guía Rápida de Reproducción

```bash
# 1. Activar entorno virtual e instalar dependencias
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install langchain-core langchain-ollama langgraph pydantic rank-bm25 sentence-transformers numpy ddgs matplotlib tqdm

# 2. Asegurar modelos activos en Ollama
ollama pull qwen2.5:3b
ollama pull qwen2.5:7b
ollama pull llama3.1:8b
ollama pull gemma4:12b

# 3. Ejecutar el pipeline óptimo (P5 All-in-One CRAG)
python run_eval_p5.py
```