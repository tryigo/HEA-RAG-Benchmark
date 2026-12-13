# High-entropy alloy question answering

This benchmark compares Closed-book and retrieval-augmented generation (RAG) answers from Qwen3.8-27B. Each of the 450 Chinese questions has two evaluation records. We report the three sets separately because question design and the retrieval collections changed between rounds.

| Set | IDs | Facts and quantities | Mechanisms | Cross-paper synthesis | Insufficient information |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | Q001–Q100 | 30 | 30 | 20 | 20 |
| Extension | Q101–Q150 | 15 | 15 | 10 | 10 |
| Expansion | Q151–Q450 | 90 | 90 | 60 | 60 |

## Reproduce the tables

Run `python3 summarize.py` with Python 3.10 or later. The script uses the standard library. It checks the question pairs, recalculates the scores from counts, and writes the summary tables. The release covers questions, evaluation counts and statistical analysis. It does not rerun retrieval, answer generation or grading.

- `questions.csv` contains the questions in Chinese.
- `per_question_metrics.csv` contains one row per question and mode. Times in seconds apply to the original set only. RAG response time includes retrieval.
- `analysis_groups.csv` identifies the set and the groups used in secondary analyses. For the first extension, `Added_source` indicates whether the rubric draws on a newly added paper. For the second, the columns record topic group, whether a target paper dates from 2026, and how many target papers were returned for synthesis questions. Blank fields are inapplicable.

## Reading the results

`summary_metrics.csv` gives question-level means by set, task and mode. F1 is calculated per answer before averaging. Citation Precision pools valid and total citations. A blank citation score means there were no citations. Abstention Accuracy applies only to insufficient-information questions.

The same model generated and graded the answers. The recorded labels include grading errors and have not been independently adjudicated. For example, the grader accepted an incorrect alloy composition in Q049 and credited a citation for incorrect numerical values in Q153. The main tables preserve the automatic scores. In `citation_sensitivity.csv`, the stricter count (`N_strict_citations` in the input) retains a valid citation only if it has linked claims and all of them were marked supported.

`paired_F1_intervals.csv` reports RAG minus Closed-book F1, resampling question pairs within task. `topic_F1_interval.csv` instead resamples whole topics in the second extension. Both use 10,000 draws and seed 20261212. The remaining tables report original timings, first-extension source groups, and second-extension results by topic, target publication year and target retrieval.
