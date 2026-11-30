import json
from pathlib import Path
import pandas as pd


def save_episode(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, default=float))


def episodes_to_dataframe(directory):
    rows = [json.loads(f.read_text()) for f in sorted(Path(directory).glob("episode_*.json"))]
    return pd.DataFrame(rows)


def _mean(df, col):
    return float(pd.to_numeric(df[col], errors="coerce").mean()) if col in df else float("nan")


def summarize(df):
    if df.empty:
        return {}
    rate = lambda c: float(df[c].fillna(False).astype(bool).mean()) if c in df else float("nan")
    return {
        "episodes": int(len(df)),
        "detection_success_rate": rate("detection_success"),
        "grasp_success_rate": rate("grasp_success"),
        "place_success_rate": rate("place_success"),
        "task_success_rate": rate("task_success"),
        "mean_translation_error_cm": _mean(df, "translation_error_cm"),
        "mean_execution_time_s": _mean(df, "execution_time_s"),
    }


def failure_distribution(df):
    if "failure_mode" not in df:
        return {}
    return df["failure_mode"].fillna("none").value_counts().to_dict()
