# 🧠 GraphRAG for Clinical Decision Support in Psychiatry

A clinical decision support prototype that reads a free-text patient case and suggests the most likely **ICD-11 mental, behavioural and neurodevelopmental disorders** (Chapter 06), with evidence, medications, NICE treatment guidance and a follow-up chat. It combines a **Neo4j knowledge graph** built from five medical sources with **semantic retrieval** and a **locally hosted LLM**, so it runs entirely on a laptop with no patient text leaving the machine.

Master's thesis project, *Development of a Knowledge Graph-Enhanced RAG Framework for Clinical Decision Support in Psychology* (University of Siegen), **accepted and presented at EHB 2026** ([see Publication](#-publication)).

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Neo4j](https://img.shields.io/badge/Neo4j-Knowledge%20Graph-4581C3?logo=neo4j&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Sentence Transformers](https://img.shields.io/badge/Embeddings-BGE-FFD21E?logo=huggingface&logoColor=black)
![LM Studio](https://img.shields.io/badge/LLM-Qwen%202.5%20(local)-6A4CE2)

> ⚠️ Research prototype only. It is not a medical device and must not be used for real diagnosis or treatment decisions.

---

## ✨ What it does

| | |
|---|---|
| **Case analysis** | Paste a clinical vignette and get the top 3 ranked ICD-11 diagnoses with confidence scores. |
| **Explainable evidence** | See exactly which phrases, symptoms and diagnostic criteria in the graph matched the case. |
| **Treatment support** | Linked psychiatric drugs (DrugBank) and NICE guideline recommendations for the top diagnosis. |
| **Clinical reasoning** | A local LLM checks whether the retrieved diagnosis is supported by the case facts. |
| **Follow-up chat** | Ask questions such as "What alternatives should be considered?" grounded in the retrieved context. |
| **Evaluation harness** | Automatic Top-1 / Top-3 / MRR / latency benchmarking against gold-labelled cases. |

<!-- Screenshots: add the app screenshots to docs/images/ and uncomment.
## 🖼️ Screenshots
| Case input | Diagnosis and evidence | Follow-up chat |
|---|---|---|
| ![](docs/images/app_input.png) | ![](docs/images/app_results.png) | ![](docs/images/app_chat.png) |
-->

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph Sources["📚 Knowledge sources"]
        ICD["WHO ICD-11<br/>Chapter 06 API"]
        NICE["NICE guidelines<br/>(PDF)"]
        DB["DrugBank"]
        HPO["Human Phenotype<br/>Ontology"]
        DO["Disease Ontology"]
    end

    subgraph Build["⚙️ Graph construction"]
        EX["Extraction<br/>API crawl · PDF parsing"]
        LLMX["LLM extraction<br/>criteria · symptoms · treatments"]
        NORM["Normalisation<br/>terminology alignment"]
        ENR["Enrichment<br/>BGE-large similarity linking"]
    end

    KG[("Neo4j<br/>knowledge graph")]

    subgraph Runtime["🔎 Hybrid retrieval"]
        EM["Evidence matcher<br/>phrase split · negation · BGE embeddings"]
        GR["Graph scoring<br/>symptoms · criteria · hierarchy"]
        SEM["Semantic candidates<br/>case ↔ disorder embeddings"]
        RR["Merge and rerank"]
    end

    LLM["Local LLM (LM Studio)<br/>reasoning and follow-up chat"]
    UI["Streamlit app"]

    ICD & NICE & DB & HPO & DO --> EX --> LLMX --> NORM --> ENR --> KG
    UI -- case text --> EM
    KG --> EM & GR & SEM
    EM --> GR --> RR
    SEM --> RR
    RR -- top 3 + drugs + guidelines --> LLM --> UI
```

### Knowledge graph schema

```mermaid
graph LR
    D((Disorder)) -- HAS_CRITERION --> C((Criterion))
    D -- HAS_SYMPTOM --> S((Symptom))
    D -- PARENT_OF --> D2((Disorder))
    D -- HAS_SYNONYM --> SY((Synonym))
    D -- EXCLUDES --> D3((Disorder))
    DR((Drug)) -- TREATS --> D
    D -- HAS_GUIDELINE --> G((TreatmentGuideline))
```

The graph starts from ~1,950 ICD-11 Chapter 06 entities and their hierarchy, synonym and exclusion relations. It is then enriched with LLM-extracted diagnostic criteria and symptoms, DrugBank indications and NICE treatment recommendations, ending at **5,283+ nodes and 36,898 relationships** after refinement and normalisation.

## 🔬 How the hybrid retrieval works

1. **Evidence matching.** The case is split into clinical phrases. Negated ("denies hallucinations") and generic phrases are dropped, and each remaining phrase is matched to `Symptom` and `Criterion` nodes with `BAAI/bge-base-en-v1.5` embeddings plus keyword overlap and domain hints.
2. **Graph scoring.** A Cypher query scores each `Disorder` by its matched symptoms and criteria, including evidence inherited through the `PARENT_OF` hierarchy.
3. **Semantic candidates.** In parallel, the full case is embedded and compared with disorder titles and criteria, so it still finds candidates when the exact symptom wording is missing from the graph.
4. **Merge and rerank.** Both candidate lists are fused and reranked into the final top 3.
5. **Grounded reasoning.** The local LLM (Qwen 2.5 14B via LM Studio) is given only the case and the retrieved diagnosis, and asked whether the case facts support it.

## 📊 Evaluation

Evaluated on **55 gold-labelled cases**: 30 synthetic vignettes and 25 real-world cases derived from published psychotherapy case studies. They cover mood, anxiety, psychotic, trauma, neurodevelopmental, OCD and substance use disorders. Adding the real cases makes the benchmark harder and more realistic than the synthetic set alone.

<p>
  <img src="docs/images/evaluation_metrics.svg" alt="Top-1 accuracy 58.2%, Top-3 accuracy 74.5%, MRR 0.648" width="49%"/>
  <img src="docs/images/rank_distribution.svg" alt="Correct diagnosis ranked 1st in 32 cases, 2nd in 4, 3rd in 5, not in top 3 in 14" width="49%"/>
</p>

| Metric | Score |
|---|---|
| Top-1 accuracy | **58.2 %** |
| Top-3 accuracy | **74.5 %** |
| Mean reciprocal rank | **0.648** |
| Average latency | ~58 s per case (MacBook Air, local LLM) |

Per-case results are in [`src/evaluation/evaluation_results.csv`](src/evaluation/evaluation_results.csv). The real cases were produced by [`src/real_case_pipeline`](src/real_case_pipeline), which extracts the case section from published case-study PDFs and uses a local LLM to turn it into a concise clinical narrative.

## 📄 Publication

This work was **accepted after double-blind peer review** and presented at the **EHB 2026 Hybrid Conference** (E-Health and Bioengineering), Iași, Romania, 14–15 November 2026.

> U. Oleh and P. Magar, "Development of a Knowledge-Graph-Enhanced RAG Framework for Clinical Decision Support in Psychology," *EHB 2026*, Iași, Romania, 2026. Proceedings forthcoming (Springer Nature).

<!-- Once published, replace the line above with the full citation and DOI link, e.g.
> U. Oleh and P. Magar, "...," in *Proceedings of EHB 2026*, Springer Nature, 2027. https://doi.org/10.xxxx/xxxxx
-->

Conference website: [ehbconference.ro](https://www.ehbconference.ro)

## 🗂️ Project structure

```
src/
├── app/                  Streamlit UI and follow-up chat
├── extraction/           ICD-11 API crawler, NICE PDF parsing, LLM extraction
├── normalization/        Cleaning and terminology alignment of LLM output
├── graph/                Graph enrichment, domain classification, DrugBank parsing
├── retrieval/            Evidence matcher, KG engine (hybrid scoring), clinical agent
├── evaluation/           Benchmark runner, cases and results
├── real_case_pipeline/   PDF → case extraction → narrative → evaluation CSV
└── settings.py           Configuration from environment variables
docs/images/              Figures used in this README
```

## 🚀 Getting started

**Requirements:** Python 3.11, [Neo4j](https://neo4j.com/download/) (Desktop or Docker), [LM Studio](https://lmstudio.ai/) serving an instruct model such as `qwen2.5-14b-instruct`.

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env      # then add your own Neo4j password
```

Start Neo4j and the LM Studio local server, then run the app from the project root:

```bash
streamlit run src/app/app.py
```

Run the benchmark:

```bash
python -m src.evaluation.evaluate_engine
```

### Data

The raw and processed data are **not** included in this repository because of licensing (DrugBank, NICE, WHO ICD-11 API terms) and copyright (published case studies). To rebuild the graph:

1. Request free ICD-11 API credentials from the [WHO ICD API](https://icd.who.int/icdapi), put them in `.env` and run `src/extraction/download_chapter06.py`.
2. Download NICE guidelines (`src/extraction/download_nice_pdfs.py`) and extract treatments with the LLM scripts in `src/extraction/`.
3. Obtain DrugBank (academic licence), HPO and Disease Ontology files and place them under `data/raw/`.
4. Import into Neo4j, then run the enrichment scripts in `src/graph/`.

## 🛠️ Tech stack

`Python` · `Neo4j / Cypher` · `Sentence-Transformers (BGE)` · `LM Studio (Qwen 2.5, Gemma 3)` · `Streamlit` · `spaCy` · `RapidFuzz` · `pandas` · `pdfminer / pypdf` · `WHO ICD-11 API`

## 👩‍💻 Author

**Pallavi Magar**: knowledge engineering, ontologies and GenAI / RAG systems.

[LinkedIn](https://linkedin.com/in/pallavi-magar06) · [GitHub](https://github.com/pallavi0699)
