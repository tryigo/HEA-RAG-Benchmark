# High-entropy alloy question answering

This benchmark pairs a Closed-book answer and a retrieval-augmented answer from Qwen3.8-27B for each of 450 Chinese questions about high-entropy alloys. The analysis covers the retrieval collections used for these questions. It does not estimate performance on the entire platform library.

## Reproduce the 450-question results

From the repository directory, run `python3 summarize_450.py` with Python 3.10 or later. No packages or network access are needed. The script checks all 900 records and recalculates each score from the counts before rounding. It prints the main results and writes five CSV files to `results_450/`.

| File | Contents |
| --- | --- |
| `metrics_450.csv` | Overall and task means, reference and citation counts, and abstentions (Table 1 and Figs. 3–5) |
| `paired_F1_450.csv` | Mean paired differences, task contributions, and counts of higher, equal and lower RAG scores (Table 2) |
| `source_coverage_90.csv` | F1 and Recall for synthesis questions grouped by how many reference publications were retrieved (Table 3) |
| `uncertainty_450.csv` | Paired and topic-level bootstrap intervals, each using 10,000 draws and seed 20261212 |
| `benchmark_450.csv` | Questions with no retained passage and shares of the net F1 change by topic membership and by task A |

Mean F1 is 0.502 for Closed-book and 0.896 for RAG. The paired difference is 0.394 (95% bootstrap interval 0.364 to 0.423). All questions count equally, including 33 for which retrieval returned no qualifying passage. The 300 questions in the 30 topic groups contribute 92.13% of the net F1 gain. A question can belong to both a topic group and task A, so the two shares do not add up to one.

## Inputs

- `questions.csv` lists the questions and four task labels. A covers facts and quantities, B mechanisms, C cross-paper synthesis and D insufficient information.
- `per_question_metrics.csv` has one row per question and mode. Each score is based on the saved evaluator judgments. Times in seconds apply to the original set only. RAG response time includes retrieval.
- `analysis_groups.csv` identifies the retrieval configuration and topic group for resampling. The paired bootstrap samples within task and configuration. The second bootstrap draws the 30 topic groups as intact ten-question units and resamples the remaining pairs within strata.
- `retrieval_counts.csv` gives the number of retained passages for each RAG response. For each of the 90 synthesis questions it also gives the numbers of distinct reference publications and matched reference publications. A match means the retrieved context included a passage from that publication. It does not establish that the needed fact appeared in the passage.

F1 is calculated per answer before averaging. Citation Precision divides the number of accepted citations by the total number supplied, pooled across responses. The stricter variant requires support for all linked claims. Abstention Accuracy applies to the 90 insufficient-information questions.

The release supports statistical analysis of saved judgments. It does not rerun retrieval, answer generation or grading.

The same model generated and graded the answers. The recorded labels include grading errors and have not been independently adjudicated. For example, the grader accepted an incorrect alloy composition in Q049 and credited a citation for incorrect numerical values in Q153. The main tables preserve the automatic scores. The stricter count (`N_strict_citations` in the input) retains a valid citation only if it has linked claims and all of them were marked supported.

## Separate analyses by configuration

Run `python3 summarize.py` for the earlier configuration-specific summaries. These provide a breakdown of the same 450 pairs. Question design and retrieval conditions differ across configurations.

| Set | IDs | Facts and quantities | Mechanisms | Cross-paper synthesis | Insufficient information |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Q001–Q100 | 30 | 30 | 20 | 20 |
| Extension | Q101–Q150 | 15 | 15 | 10 | 10 |
| Expansion | Q151–Q450 | 90 | 90 | 60 | 60 |

The `Added_source` field describes the first extension. For the second extension, `Topic_group`, `Target_2026` and `Targets_returned` describe topic membership, publication year and retrieval. Use `retrieval_counts.csv` for source coverage across all 90 synthesis questions.

`summary_metrics.csv` and `paired_F1_intervals.csv` contain results by configuration. The remaining outputs cover timing, citation sensitivity, source groups, topic groups, publication year and retrieval counts.
