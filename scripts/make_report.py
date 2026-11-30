import argparse, json
from pathlib import Path
import _path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.evaluation.metrics import episodes_to_dataframe, summarize, failure_distribution

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results/benchmark_v1")
a = ap.parse_args()
d = Path(a.results)
df = episodes_to_dataframe(d)
s = summarize(df)
if not df.empty:
    plt.figure(); df["execution_time_s"].dropna().hist(bins=20)
    plt.xlabel("Execution time (s)"); plt.ylabel("Episodes"); plt.savefig(d / "execution_time.png"); plt.close()
    f = failure_distribution(df)
    plt.figure(figsize=(8, 4)); plt.bar(list(f), list(f.values())); plt.xticks(rotation=30, ha="right")
    plt.tight_layout(); plt.savefig(d / "failure_modes.png"); plt.close()
    plt.figure(); plt.bar(["detect", "grasp", "place", "task"],
                          [s["detection_success_rate"], s["grasp_success_rate"], s["place_success_rate"], s["task_success_rate"]])
    plt.ylim(0, 1); plt.savefig(d / "success_rates.png"); plt.close()
    lines = ["# Benchmark report", "", "```json", json.dumps(s, indent=2), "```", "", "## Failure modes"]
    lines += ["- %s: %d" % (k, v) for k, v in f.items()]
    (d / "report.md").write_text("\n".join(lines))
print(json.dumps(s, indent=2))
