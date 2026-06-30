# HSLAEF — Hybrid Semantic–Lexical Answer Evaluation Framework

Implementation of the research paper:  
**"A Hybrid Semantic and Lexical Similarity Framework for Automated Subjective Answer Evaluation"**

Evaluates student answers against reference answers using a weighted fusion of semantic understanding (SBERT) and lexical overlap (SequenceMatcher), assigning marks out of 10.

---

## Architecture

```
Reference Answer + Student Answer
          │
          ▼
  [Pre-processing]
  lowercase → strip → remove punctuation → tokenize
          │
          ├──► [SBERT Encoding]
          │    all-MiniLM-L6-v2 → 384-dim embeddings → cosine similarity
          │    Sem_Score = (cos_sim + 1) / 2
          │
          └──► [Lexical Overlap]
               SequenceMatcher → longest common subsequence ratio
          │
          ▼
  Final_Sim = 0.70 × Sem_Score + 0.30 × Lex_Score   [Eq. 8]
  Final_Score = Final_Sim × max_marks                 [Eq. 9]
```

---

## Results

> Results below are from running the notebook on the 50-sample manually curated dataset.  
> Update these values after running — they may vary slightly from the paper.

### Table 4 — Comparative Evaluation

| Model | Pearson ↑ | Spearman ↑ | MSE ↓ |
|-------|-----------|------------|-------|
| TF-IDF | 0.2836 | 0.3662 | 17.8801 |
| USE | 0.5632 | 0.5644 | 11.0723 |
| RoBERTa | 0.3428 | 0.3543 | 30.4220 |
| SBERT | 0.6626 | 0.6520 | 20.5815 |
| **HSLAEF (Proposed)** | **0.5090** | **0.5399** | **15.1789** |

### Table 5 — Ablation Study

| Configuration | Pearson | Spearman | MSE |
|---------------|---------|----------|-----|
| Semantic Only (SBERT) | 0.6626 | 0.6520 | 20.5815 |
| Lexical Only (SequenceMatcher) | 0.2214 | 0.2862 | 12.5810 |
| **HSLAEF (Combined)** | **0.5090** | **0.5399** | **15.1789** |

---

## Dataset

50 manually curated QA pairs with human-assigned scores (0–10).

Human scoring criteria:
- **8–10** — Semantically complete and accurate
- **5–7** — Partially correct or incomplete
- **1–4** — Weak or minimally relevant
- **0** — Incorrect or irrelevant

Human scores were labeled manually — not derived from the scoring function.

---

## Tech Stack

| Component | Tool |
|-----------|------|
| Semantic model | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Lexical overlap | `difflib.SequenceMatcher` |
| Baselines | TF-IDF (`scikit-learn`), USE (`tensorflow-hub`), RoBERTa (`transformers`) |
| Evaluation | `scipy` (Pearson, Spearman), `sklearn` (MSE) |
| Demo UI | `gradio` |

---

## Setup

```bash
pip install sentence-transformers scikit-learn gradio matplotlib pandas scipy tensorflow tensorflow-hub transformers torch
```

Open `HSLAEF_Automated_Answer_Evaluation.ipynb` in Google Colab or Jupyter and run all cells.

> **Recommended:** Run on Google Colab with GPU runtime — RoBERTa and USE are significantly slower on CPU.

---

## Project Structure

```
HSLAEF-Answer-Evaluation/
│
├── HSLAEF_Automated_Answer_Evaluation.ipynb
├── README.md
└── assets/                  # add after running the notebook
    ├── fig6_model_comparison.png
    ├── fig7_ablation.png
    └── demo.png
```
