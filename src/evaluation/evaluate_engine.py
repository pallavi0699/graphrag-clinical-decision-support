import csv
import json
import time
from pathlib import Path
import re
from rapidfuzz import fuzz

from src.retrieval.retrieval_engine import KGEngine
from src.retrieval.agent import ClinicalAgent


# -------------------------------
# Database Configuration
# -------------------------------

from src.settings import NEO4J_URI, NEO4J_USER, NEO4J_PASS


# -------------------------------
# File Paths
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent
CASES_CSV = BASE_DIR / "evaluation_cases.csv"
RESULTS_JSON = BASE_DIR / "evaluation_results.json"
RESULTS_CSV = BASE_DIR / "evaluation_results.csv"


# -------------------------------
# Matching Utilities (FIXED)
# -------------------------------

def normalize_text(text: str) -> str:
    t = (text or "").strip().lower()
    t = re.sub(r"[-_/]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def is_match(pred: str, acceptable_list: list[str], threshold: int = 82):
    p = normalize_text(pred)
    acc = [normalize_text(a) for a in acceptable_list]

    # exact
    if p in acc:
        return True

    # containment + token match
    for a in acc:
        if p in a or a in p:
            return True

        if set(p.split()).issubset(set(a.split())):
            return True

    # fuzzy
    best = max(fuzz.ratio(p, a) for a in acc) if acc else 0
    return best >= threshold


# -------------------------------
# Load Cases
# -------------------------------

def load_cases(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


# -------------------------------
# Evaluation Function
# -------------------------------

def evaluate():

    print(f"\nLoading evaluation cases from: {CASES_CSV}")

    kg = KGEngine(NEO4J_URI, NEO4J_USER, NEO4J_PASS)
    agent = ClinicalAgent(kg, NEO4J_URI, NEO4J_USER, NEO4J_PASS)

    cases = load_cases(CASES_CSV)

    total = 0
    top1_correct = 0
    top3_correct = 0
    reciprocal_rank_sum = 0
    detailed_results = []

    print("\nStarting evaluation...\n")

    for case in cases:

        case_id = case["case_id"]
        case_text = case["case_text"]

        gold = normalize_text(case["gold_diagnosis"])

        acceptable = [
            normalize_text(x) for x in case["acceptable_top3"].split("|") if x.strip()
        ]

        print(f"Evaluating {case_id}...")

        start = time.time()

        result = agent.run_pipeline(case_text)

        elapsed = time.time() - start

        if not result:
            detailed_results.append({
                "case_id": case_id,
                "predictions": [],
                "gold": gold,
                "acceptable": acceptable,
                "top1_correct": False,
                "top3_correct": False,
                "reciprocal_rank": 0,
                "latency_sec": round(elapsed, 3)
            })
            total += 1
            continue

        predictions = [normalize_text(r["disorder"]) for r in result["ranked"]]

        # ensure at least 3 predictions
        while len(predictions) < 3:
            predictions.append("")

        # -----------------------------
        # Top-1 Accuracy
        # -----------------------------
        case_top1 = is_match(predictions[0], acceptable)

        if case_top1:
            top1_correct += 1

        # -----------------------------
        # Top-3 Accuracy
        # -----------------------------
        case_top3 = any(
            is_match(pred, acceptable)
            for pred in predictions[:3]
        )

        if case_top3:
            top3_correct += 1

        # -----------------------------
        # Mean Reciprocal Rank
        # -----------------------------
        reciprocal_rank = 0

        for i, pred in enumerate(predictions[:3]):
            if is_match(pred, acceptable):
                reciprocal_rank = 1 / (i + 1)
                break

        reciprocal_rank_sum += reciprocal_rank

        # -----------------------------
        # Store detailed result
        # -----------------------------
        detailed_results.append({
            "case_id": case_id,
            "predictions": predictions,
            "gold": gold,
            "acceptable": acceptable,
            "top1_correct": case_top1,
            "top3_correct": case_top3,
            "reciprocal_rank": round(reciprocal_rank, 3),
            "latency_sec": round(elapsed, 3)
        })

        total += 1

    # -----------------------------
    # Final Metrics
    # -----------------------------

    avg_latency = sum(r["latency_sec"] for r in detailed_results) / max(1, total)
    mrr = reciprocal_rank_sum / max(1, total)

    summary = {
        "total_cases": total,
        "top1_accuracy": round(top1_correct / max(1, total), 3),
        "top3_accuracy": round(top3_correct / max(1, total), 3),
        "mean_reciprocal_rank": round(mrr, 3),
        "average_latency_sec": round(avg_latency, 3),
        "details": detailed_results
    }

    # -----------------------------
    # Print Summary
    # -----------------------------

    print("\n==============================")
    print("Evaluation Summary")
    print("==============================")

    print(f"Total Cases: {summary['total_cases']}")
    print(f"Top-1 Accuracy: {summary['top1_accuracy']}")
    print(f"Top-3 Accuracy: {summary['top3_accuracy']}")
    print(f"Mean Reciprocal Rank (MRR): {summary['mean_reciprocal_rank']}")
    print(f"Average Response Time: {summary['average_latency_sec']} sec")

    # -----------------------------
    # Save JSON
    # -----------------------------

    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # -----------------------------
    # Save CSV
    # -----------------------------

    with open(RESULTS_CSV, "w", newline="", encoding="utf-8") as f:

        writer = csv.writer(f)

        writer.writerow([
            "case_id",
            "gold",
            "predictions",
            "top1_correct",
            "top3_correct",
            "reciprocal_rank",
            "latency_sec"
        ])

        for row in detailed_results:
            writer.writerow([
                row["case_id"],
                row["gold"],
                " | ".join(row["predictions"]),
                row["top1_correct"],
                row["top3_correct"],
                row["reciprocal_rank"],
                row["latency_sec"]
            ])

    print(f"\nSaved JSON results to: {RESULTS_JSON}")
    print(f"Saved CSV results to: {RESULTS_CSV}")


# -------------------------------
# Run Evaluation
# -------------------------------

if __name__ == "__main__":
    evaluate()