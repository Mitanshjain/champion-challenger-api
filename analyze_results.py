import sys
from collections import defaultdict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from app.services.logger import fetch_all

MIN_SAMPLE_SIZE = 200  # don't trust a comparison below this many labeled rows per model


def label_to_int(label: str) -> int:
    return 1 if label == "approved" else 0


def main():
    rows = fetch_all()
    labeled_rows = [r for r in rows if r["actual_outcome"] is not None]

    if not labeled_rows:
        print("No labeled rows yet. Send some /feedback requests first.")
        sys.exit(0)

    by_model = defaultdict(lambda: {"y_true": [], "y_pred": []})
    for r in labeled_rows:
        by_model[r["model_used"]]["y_true"].append(label_to_int(r["actual_outcome"]))
        by_model[r["model_used"]]["y_pred"].append(label_to_int(r["prediction"]))

    print(f"{'Model':<12}{'Samples':<10}{'Accuracy':<10}{'Precision':<11}{'Recall':<9}{'F1':<8}")
    print("-" * 60)

    summary = {}
    for model_name in ("champion", "challenger"):
        data = by_model.get(model_name)
        if not data or len(data["y_true"]) == 0:
            print(f"{model_name:<12}{'0':<10}{'--':<10}{'--':<11}{'--':<9}{'--':<8}")
            continue

        y_true, y_pred = data["y_true"], data["y_pred"]
        n = len(y_true)
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        summary[model_name] = {"n": n, "acc": acc}
        print(f"{model_name:<12}{n:<10}{acc:<10.4f}{prec:<11.4f}{rec:<9.4f}{f1:<8.4f}")

    print()

    champ = summary.get("champion")
    chall = summary.get("challenger")

    if not champ or not chall:
        print("Not enough data from both models yet to give a verdict.")
        return

    if champ["n"] < MIN_SAMPLE_SIZE or chall["n"] < MIN_SAMPLE_SIZE:
        print(
            f"Sample size too small to trust this comparison "
            f"(need >= {MIN_SAMPLE_SIZE} labeled rows per model). "
            f"Champion: {champ['n']}, Challenger: {chall['n']}. Keep collecting data."
        )
        return

    diff = chall["acc"] - champ["acc"]
    if diff > 0.01:
        print(f"VERDICT: Challenger outperforms Champion by {diff:.4f} accuracy. "
              f"Consider increasing CHALLENGER_TRAFFIC_PERCENT in config.py.")
    elif diff < -0.01:
        print(f"VERDICT: Challenger underperforms Champion by {abs(diff):.4f} accuracy. "
              f"Consider discarding the Challenger.")
    else:
        print("VERDICT: No meaningful difference yet. Keep collecting data.")


if __name__ == "__main__":
    main()