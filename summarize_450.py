"""Reproduce the pooled 450-question analysis with Python 3.10 or later."""

import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results_450"
MODES = ("closed_book", "rag")
SCORES = ("Precision", "Recall", "F1", "Faithfulness", "Hallucination_Rate")
COUNTS = ("N_generated", "N_correct", "N_reference", "N_covered",
          "N_valid_citations", "N_all_citations", "strict")
SEED = 20261212
DRAWS = 10_000


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def index(name, keys, columns=("Question_ID",)):
    rows = read(name)
    indexed = {}
    for row in rows:
        key = tuple(row[c] for c in columns)
        indexed[key[0] if len(key) == 1 else key] = row
    if len(rows) != len(indexed) or set(indexed) != set(keys):
        raise ValueError(f"Missing, duplicate or unexpected keys in {name}")
    return indexed


def measure(row):
    """Recalculate scores from counts, allowing for rounding to six decimals."""
    counts = {k: int(v) for k, v in row.items() if k.startswith("N_")}
    n, correct = counts["N_generated"], counts["N_correct"]
    ref, covered = counts["N_reference"], counts["N_covered"]
    yes, no = counts["N_supported"], counts["N_unsupported"]
    total, valid = counts["N_all_citations"], counts["N_valid_citations"]
    strict = counts["N_strict_citations"]
    q = row["Question_ID"]
    if not (n > 0 and ref > 0 and 0 <= correct <= n and 0 <= covered <= ref
            and yes >= 0 and no >= 0 and yes + no == n and 0 <= strict <= valid <= total):
        raise ValueError(f"Inconsistent counts for {q}")
    if row["Abstention"] not in (("0", "1") if row["Type"] == "D" else ("",)):
        raise ValueError(f"Invalid abstention label for {q}")
    p, r = correct / n, covered / ref
    scores = dict(Precision=p, Recall=r, F1=2*p*r/(p+r) if p+r else 0,
                  Faithfulness=yes/n, Hallucination_Rate=no/n,
                  Citation_Precision=valid/total if total else None)
    for field, score in scores.items():
        if score is None:
            if row[field]:
                raise ValueError(f"Unexpected {field} for {q}")
        elif not math.isclose(float(row[field]), score, abs_tol=5.01e-7):
            raise ValueError(f"Check {field} for {q}")
    return {**row, **counts, **scores, "strict": strict}


def summarize(task, mode, rows):
    result = dict(Task=task, Mode=mode, Questions=len(rows))
    result.update({k: mean(r[k] for r in rows) for k in SCORES})
    result.update({k: sum(r[k] for r in rows) for k in COUNTS})
    citations = result["N_all_citations"]
    abstain = [int(r["Abstention"]) for r in rows if r["Type"] == "D"]
    result.update(Citation_Precision=result["N_valid_citations"]/citations if citations else "",
                  Strict_citation_ratio=result["strict"]/citations if citations else "",
                  Correct_abstentions=sum(abstain) if abstain else "", Eligible=len(abstain),
                  Abstention_Accuracy=mean(abstain) if abstain else "")
    return result


def interval(method, strata, delta):
    # A topic contributes the sum of its ten differences as one sampling unit.
    rng = random.Random(SEED)
    n = len(delta)
    draws = sorted(sum(sum(rng.choices(s, k=len(s))) for s in strata) / n
                   for _ in range(DRAWS))

    def percentile(p):
        pos = (len(draws)-1) * p
        i = int(pos)
        return draws[i] + (draws[i+1] - draws[i]) * (pos-i)

    return dict(Method=method, N=n, Estimate=mean(delta.values()), Low_95=percentile(.025),
                High_95=percentile(.975), Replicates=DRAWS, Seed=SEED)


def main():
    ids = [f"Q{i:03d}" for i in range(1, 451)]
    questions = index("questions.csv", ids)
    groups = index("analysis_groups.csv", ids)
    retrieval = index("retrieval_counts.csv", ids)
    labels = index("per_question_metrics.csv", [(q, m) for q in ids for m in MODES],
                   ("Question_ID", "Mode"))
    records = {key: measure(row) for key, row in labels.items()}
    task = {q: questions[q]["Type"] for q in ids}
    if Counter(task.values()) != dict(A=135, B=135, C=90, D=90):
        raise ValueError("Unexpected task counts")
    config = {q: groups[q]["Retrieval_config"] for q in ids}
    if Counter(config.values()) != dict(R1=100, R2=50, R3=300):
        raise ValueError("Unexpected retrieval configuration counts")

    topics, matched = defaultdict(list), defaultdict(list)
    delta = {}
    empty = 0
    for q in ids:
        closed, rag = (records[q, m] for m in MODES)
        if not (closed["Type"] == rag["Type"] == task[q]
                and closed["N_reference"] == rag["N_reference"] and closed["Model"] == rag["Model"]):
            raise ValueError(f"Unmatched pair for {q}")
        delta[q] = rag["F1"] - closed["F1"]
        topic = groups[q]["Topic_group"]
        if bool(topic) != (config[q] == "R3"):
            raise ValueError(f"Unexpected topic assignment for {q}")
        if topic:
            topics[topic].append(q)
        row = retrieval[q]
        passages = int(row["Passages"])
        if not 0 <= passages <= 8:
            raise ValueError(f"Passage count out of range for {q}")
        empty += passages == 0
        if task[q] == "C":
            targets, hits = int(row["Reference_sources"]), int(row["Matched_sources"])
            if not (targets > 0 and 0 <= hits <= min(targets, passages)):
                raise ValueError(f"Inconsistent source counts for {q}")
            if config[q] == "R3" and targets != 2:
                raise ValueError(f"Expected two reference publications for {q}")
            matched["All" if hits == targets else "Some" if hits else "None"].append(q)
            matched["Overall"].append(q)
        elif row["Reference_sources"] or row["Matched_sources"]:
            raise ValueError(f"Unexpected source counts for {q}")
    if set(topics) != {f"G{i:02d}" for i in range(1, 31)} or any(
        Counter(task[q] for q in qs) != dict(A=3, B=3, C=2, D=2)
        for qs in topics.values()
    ):
        raise ValueError("Unexpected topic structure")

    metrics, pairs, coverage = [], [], []
    for t in ("A", "B", "C", "D", "Overall"):
        qs = [q for q in ids if t == "Overall" or task[q] == t]
        diffs = [delta[q] for q in qs]
        pairs.append(dict(Task=t, N=len(qs), Mean_change=mean(diffs),
                          Contribution=sum(diffs)/len(ids), Higher=sum(d > 1e-12 for d in diffs),
                          Equal=sum(abs(d) <= 1e-12 for d in diffs), Lower=sum(d < -1e-12 for d in diffs)))
        for m in MODES:
            metrics.append(summarize(t, m, [records[q, m] for q in qs]))
    for g in ("All", "Some", "None", "Overall"):
        qs = matched[g]
        row = dict(Group=g, Questions=len(qs))
        for col in ("F1", "Recall"):
            for m in MODES:
                label = "RAG" if m == "rag" and col == "F1" else m
                row[f"{col}_{label}"] = mean(records[q, m][col] for q in qs)
        coverage.append(row)

    def strata(qs):
        by_stratum = defaultdict(list)
        for q in qs:
            by_stratum[config[q], task[q]].append(delta[q])
        return list(by_stratum.values())

    other = [q for q in ids if not groups[q]["Topic_group"]]
    totals = [sum(delta[q] for q in qs) for qs in topics.values()]
    intervals = [
        interval("Paired, stratified by task and retrieval configuration", strata(ids), delta),
        interval("Intact topic groups where available, other pairs stratified as above",
                 strata(other) + [totals], delta),
    ]
    net = sum(delta.values())
    scope = dict(Questions=len(ids), Without_passages=empty, Topic_groups=len(topics),
                 Topic_questions=len(ids)-len(other), Topic_share_of_net_F1=sum(totals)/net,
                 Task_A_share_of_net_F1=pairs[0]["Contribution"]/mean(delta.values()))
    OUT.mkdir(exist_ok=True)
    for name, rows in [("metrics_450", metrics), ("paired_F1_450", pairs),
                       ("source_coverage_90", coverage), ("uncertainty_450", intervals),
                       ("benchmark_450", [scope])]:
        save(name + ".csv", rows)
    print(f"{len(ids)} question pairs, {len(records)} responses")
    for row in metrics[-2:]:
        print(row["Mode"], " ".join(f"{k}={row[k]:.3f}" for k in
              (*SCORES, "Citation_Precision", "Abstention_Accuracy")))
    for r in intervals:
        print(f"{r['Method']}: {r['Estimate']:.3f} (95% CI {r['Low_95']:.3f} to {r['High_95']:.3f})")
    print(f"Questions with no retained passage: {empty}")
    print(f"Topic groups' share of the net F1 gain: {scope['Topic_share_of_net_F1']:.2%}")
    print(f"Tables saved in {OUT.name}/")


if __name__ == "__main__":
    main()

