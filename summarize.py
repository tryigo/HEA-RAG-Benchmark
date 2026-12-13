"""Reproduce the HEA benchmark tables with Python 3.10 or later."""
import csv
import math
from collections import Counter
from pathlib import Path
from random import Random
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
MODES = ("closed_book", "rag")
BLOCKS = {"Original": 100, "Extension": 50, "Expansion": 300}
SEED = 20261212
DRAWS = 10_000


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (ROOT / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check(test, message):
    if not test:
        raise ValueError(message)


def recalculate(row):
    key = (row["Question_ID"], row["Mode"])
    counts = {k[2:]: int(v) for k, v in row.items() if k.startswith("N_")}
    n, m = counts["generated"], counts["reference"]
    valid, total = counts["valid_citations"], counts["all_citations"]
    check(min(counts.values()) >= 0 and min(n, m) > 0
          and counts["correct"] <= n and counts["covered"] <= m
          and counts["supported"] + counts["unsupported"] == n
          and counts["strict_citations"] <= valid <= total, key)
    p, r = counts["correct"] / n, counts["covered"] / m
    scores = dict(Precision=p, Recall=r, F1=2*p*r/(p+r) if p+r else 0,
                  Faithfulness=counts["supported"]/n, Hallucination_Rate=counts["unsupported"]/n,
                  Citation_Precision=valid/total if total else "")
    for metric, value in scores.items():
        same = row[metric] == "" if value == "" else abs(float(row[metric])-value) <= 5.001e-7
        check(same, (key, metric))
    check(row["Abstention"] in (("0", "1") if row["Type"] == "D" else ("",)), key)
    row.update(scores)
    return row


def interval(draws):
    values = sorted(draws)
    def percentile(p):
        x = (len(values)-1)*p
        i = math.floor(x)
        return values[i] + (x-i)*(values[i+1]-values[i])
    return dict(Low_95=percentile(.025), High_95=percentile(.975))


def pooled(rows, name):
    return sum(int(row["N_" + name + "_citations"]) for row in rows)


def summarize():
    questions = read("questions")
    groups = read("analysis_groups")
    ids = [f"Q{i:03d}" for i in range(1, 451)]
    check([q["Question_ID"] for q in questions] == ids, "Check question IDs")
    check(len({q["Question"] for q in questions}) == 450, "Duplicate question text")
    check([q["Question_ID"] for q in groups] == ids, "Check analysis groups")
    check([q["Block"] for q in groups] == [b for b,n in BLOCKS.items() for _ in range(n)],
          "Unexpected block assignment")
    kinds = {q["Question_ID"]: q["Type"] for q in questions}
    raw = read("per_question_metrics")
    data = {(r["Question_ID"], r["Mode"]): recalculate(r) for r in raw}
    check(len(raw) == 900 and set(data) == {(q,m) for q in ids for m in MODES}, "Missing pair")
    check(all(data[q,m]["Type"] == kinds[q] for q,m in data), "Inconsistent category")

    def f1(q, mode):
        return data[q,mode]["F1"]

    def delta(q):
        return f1(q, "rag") - f1(q, "closed_book")

    stats, intervals, citations = [], [], []
    for block, n in BLOCKS.items():
        block_ids = [g["Question_ID"] for g in groups if g["Block"] == block]
        strata = []
        for scope in ("ALL", "A", "B", "C", "D"):
            keys = [q for q in block_ids if scope == "ALL" or kinds[q] == scope]
            if scope != "ALL":
                strata.append([delta(q) for q in keys])
            for mode in MODES:
                rows = [data[q,mode] for q in keys]
                summary = dict(Block=block, Scope=scope, Mode=mode, Questions=len(rows))
                for k in ("Precision", "Recall", "F1", "Faithfulness", "Hallucination_Rate"):
                    summary[k] = mean(r[k] for r in rows)
                valid, total = pooled(rows, "valid"), pooled(rows, "all")
                abst = [int(r["Abstention"]) for r in rows if r["Type"] == "D"]
                summary.update(N_valid_citations=valid, N_all_citations=total,
                               Citation_Precision=valid/total if total else "",
                               Correct_abstentions=sum(abst) if abst else "",
                               Abstention_Questions=len(abst),
                               Abstention_Accuracy=mean(abst) if abst else "")
                stats.append(summary)
                if scope == "ALL":
                    strict = pooled(rows, "strict")
                    citations.append(dict(Block=block, Mode=mode, Total=total, Automatic=valid,
                                          All_linked_claims_supported=strict, Ratio=strict/total if total else ""))
        check(list(map(len, strata)) == [3*n//10, 3*n//10, n//5, n//5], block)
        rng = Random(SEED)
        ci = interval(sum(sum(rng.choices(s, k=len(s))) for s in strata)/n for _ in range(DRAWS))
        diffs = [delta(q) for q in block_ids]
        intervals.append(dict(Block=block, Pairs=n, Delta_F1=mean(diffs), **ci, Replicates=DRAWS,
                              Seed=SEED, Higher=sum(d > 1e-12 for d in diffs),
                              Equal=sum(abs(d) <= 1e-12 for d in diffs), Lower=sum(d < -1e-12 for d in diffs)))
    save("summary_metrics", stats)
    save("paired_F1_intervals", intervals)
    save("citation_sensitivity", citations)

    timing = []
    for mode in MODES:
        rows = [data[q,mode] for q in ids[:100]]
        check(all(abs(float(r["Generation_Time_s"]) + float(r["Retrieval_Time_s"] or 0)
                      - float(r["Response_Time_s"])) < 1e-5 for r in rows), "Timing inconsistency")
        def times(field):
            return [float(r[field + "_Time_s"]) for r in rows]
        timing.append(dict(Mode=mode, Questions=len(rows), Mean_generation_s=mean(times("Generation")),
                           Mean_retrieval_s=mean(times("Retrieval")) if mode == "rag" else "",
                           Mean_response_s=mean(times("Response")), Median_response_s=median(times("Response"))))
    save("original_timing_summary", timing)

    source_groups = []
    for label, value in [("Added source cited by rubric", "1"), ("Earlier sources only", "0")]:
        keys = [g["Question_ID"] for g in groups if g["Added_source"] == value]
        a, b = [mean(f1(q,m) for q in keys) for m in MODES]
        source_groups.append(dict(Reference_group=label, Questions=len(keys), F1_closed_book=a,
                                  F1_RAG=b, Difference=b-a))
    save("extension_by_source", source_groups)

    latest = groups[150:]
    topic_names = sorted({g["Topic_group"] for g in latest})
    check(len(topic_names) == 30 and "" not in topic_names, "Topic groups")
    topics = []
    for topic in topic_names:
        keys = [g["Question_ID"] for g in latest if g["Topic_group"] == topic]
        check(Counter(kinds[q] for q in keys) == dict(A=3, B=3, C=2, D=2), topic)
        topics.append(dict(Group=topic, Questions=len(keys), Mean_change_in_F1=mean(map(delta, keys))))
    save("expansion_by_topic", topics)
    means = [row["Mean_change_in_F1"] for row in topics]
    rng = Random(SEED)
    ci = interval(sum(rng.choices(means, k=len(means)))/len(means) for _ in range(DRAWS))
    save("topic_F1_interval", [dict(Block="Expansion", Topic_groups=len(means), Replicates=DRAWS,
                                    Seed=SEED, Delta_F1=mean(means), **ci)])

    def by_mode(keys):
        return {"Mean_F1_" + m: mean(f1(q,m) for q in keys) for m in MODES}

    years = []
    for label, values in [("No target dated 2026", ("0",)), ("At least one target dated 2026", ("1",)),
                          ("All answerable items", ("0", "1"))]:
        keys = [g["Question_ID"] for g in latest if g["Target_2026"] in values]
        scores = by_mode(keys)
        years.append(dict(Scope=label, Questions=len(keys), **scores,
                          Delta_F1=scores["Mean_F1_rag"]-scores["Mean_F1_closed_book"]))
    check(years[-1]["Questions"] == 240, "Publication-year split")
    save("expansion_by_year", years)
    retrieval = []
    for hits in (2, 1, 0):
        keys = [g["Question_ID"] for g in latest if g["Targets_returned"] == str(hits)]
        retrieval.append(dict(Target_sources_returned=hits, Questions=len(keys), **by_mode(keys)))
    check(sum(r["Questions"] for r in retrieval) == 60, "Comparison questions")
    save("cross_literature_retrieval", retrieval)
    for row in intervals:
        print("{Block}: {Pairs} pairs, F1 change {Delta_F1:+.3f} (95% CI {Low_95:.3f}, {High_95:.3f})".format(**row))


if __name__ == "__main__":
    summarize()
