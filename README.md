# High-entropy alloy question answering

The benchmark pairs a Closed-book answer and a retrieval-augmented (RAG) answer to each of 450 Chinese-language questions about high-entropy alloys. Qwen3.8-27B generated and graded all 900 answers.

## Reproduce the results

Run `python3 summarize_450.py` from this directory with Python 3.10 or later. The script uses only the standard library. It checks the recorded counts and scores, prints the main results and writes five tables to `results_450/`. It reproduces the statistics from saved judgments without rerunning retrieval, generation or scoring.

| File | Contents |
| --- | --- |
| `metrics_450.csv` | Overall and task scores, citation counts and abstentions (Table 1 and Figs. 3–5) |
| `paired_F1_450.csv` | Paired F1 differences, task contributions and counts of higher, equal and lower RAG scores (Table 2) |
| `source_coverage_90.csv` | F1 and Recall by reference coverage for the 90 synthesis questions (Table 3) |
| `uncertainty_450.csv` | Paired and topic-level bootstrap intervals |
| `benchmark_450.csv` | Questions with no retained passage and shares of the net F1 gain by topic membership and by task A |

Mean F1 was 0.502 for Closed-book and 0.896 for RAG. The mean paired difference was 0.394 (95% bootstrap interval 0.364 to 0.423). All 450 pairs carry equal weight, including the 33 for which no passage met the retrieval threshold.

## Data

Join the files on `Question_ID`.

- `questions.csv` gives the question text and task. A covers facts and quantities, B mechanisms, C cross-paper synthesis and D insufficient information.
- `per_question_metrics.csv` records claim counts, citations and scores for each question and mode. Timing is available for R1 only. RAG response time includes retrieval.
- `analysis_groups.csv` identifies the retrieval configuration and, where applicable, the topic group (G01–G30). Each group contains ten questions about three publications. A blank topic field indicates a question outside these groups.
- `retrieval_counts.csv` gives the number of retained passages per question. For task C, it also counts distinct reference publications and how many appeared in the retrieved passages. A match alone does not establish that the passage contains the requested fact.

## Retrieval and analysis

Each question has one retrieval configuration. Both modes used the same model weights and Ollama version for that question. Only RAG received retrieved text.

| Retrieval_config | Collection | Candidate selection | Ollama |
| --- | --- | --- | --- |
| R1 | 11 sources (6 full texts and 5 abstract-based summaries) | Retrieval service followed by weighted ranking | 0.32.14 |
| R2 | 13 sources (8 full texts and 5 abstract-based summaries) | In-memory ranking of 234 passages | 0.40.21 |
| R3 | 103 sources (8 full texts, 5 abstract-based summaries and 90 abstracts) | In-memory ranking of 324 passages | 0.40.21 |

The collections overlap. The estimates apply to the questions and retrieval conditions tested here. The paired bootstrap resamples within each task and configuration. The topic bootstrap resamples the 30 groups intact and the remaining pairs within each task and configuration. Both use 10,000 draws and seed 20261212.

F1 is computed for each answer before averaging. Citation Precision divides accepted citations by all citations pooled across answers. The stricter count (`N_strict_citations`) requires at least one linked claim and support for every linked claim. Abstention Accuracy applies to the 90 task D questions.

The automatic judgments have not been independently adjudicated. For example, the grader accepted an incorrect alloy composition in Q049 and credited a citation for incorrect numerical values in Q153. The analysis preserves the recorded judgments.
