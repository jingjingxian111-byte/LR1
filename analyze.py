"""Recompute LR1 figures, tables and service limits solely from recorded results."""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np

from bench import dump


def summary(rows):
    good = [row for row in rows if row["status"] == "ok"]
    ttft = [row["ttft_s"] for row in good]
    tpot = [row["tpot_s"] for row in good]
    result = {"planned": len(rows), "valid": len(good), "failed": len(rows) - len(good)}
    if not good:
        return result
    result.update(
        ttft_median=statistics.median(ttft), ttft_min=min(ttft), ttft_max=max(ttft),
        tpot_median=statistics.median(tpot),
        e2e_median=statistics.median(row["e2e_s"] for row in good),
        prefill_proxy=statistics.median(row["prompt_tokens"] / row["ttft_s"] for row in good),
    )
    server_prefill = [
        row["server_timings"]["prompt_per_second"] for row in good
        if row.get("server_timings", {}).get("prompt_per_second") is not None
    ]
    if server_prefill:
        result["server_prefill_median"] = statistics.median(server_prefill)
    return result


def load_summary(rows, limits):
    result = summary(rows)
    good = [row for row in rows if row["status"] == "ok"]
    duration = max(row.get("t_last_s", row["t_done_s"]) for row in rows) - min(row["t0_s"] for row in rows)
    eligible = [row for row in good if row["ttft_s"] <= limits["ttft_s"] and
                row["tpot_s"] <= limits["tpot_s"]]
    ordered = sorted(row["ttft_s"] for row in good)
    rank = math.ceil(0.9 * len(rows))
    p90 = ordered[rank - 1] if rank <= len(ordered) else None
    result.update(
        wall_s=duration, ttft_p90=p90,
        tokens_per_s=sum(row["output_tokens"] or 0 for row in rows) / duration,
        requests_per_s=len(good) / duration, goodput=len(eligible) / duration,
        within_both=len(eligible),
        slo_met=(p90 is not None and p90 <= limits["ttft_s"] and
                 result["tpot_median"] <= limits["tpot_s"]),
    )
    return result


def verify_rows(rows, config):
    expected = {request["id"] for request in config["requests"]}
    observed = {row["id"] for row in rows}
    if observed != expected or len(rows) != len(expected):
        raise ValueError("recorded IDs do not match the predeclared plan")
    for row in rows:
        if row["status"] == "ok":
            if row["t1_s"] != row["chunks"][0] or row["t_last_s"] != row["chunks"][-1]:
                raise ValueError(f"stream boundary mismatch for {row['id']}")
            if (row["prompt_tokens"], row["output_tokens"]) != (
                row["target_prompt_tokens"], row["target_output_tokens"]
            ):
                raise ValueError(f"token count mismatch for {row['id']}")
            if row["e2e_s"] != row["t_last_s"] - row["t0_s"]:
                raise ValueError(f"duration mismatch for {row['id']}")


def csv_rows(file, rows):
    columns = list(dict.fromkeys(name for row in rows for name in row))
    with file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def save_figure(file, xlabel, ylabel, draw):
    fig, ax = plt.subplots(figsize=(7.2, 3.1), layout="constrained")
    ax.grid(alpha=0.3)
    ax.set(xlabel=xlabel, ylabel=ylabel)
    draw(ax)
    fig.savefig(file, dpi=150)
    plt.close(fig)


def analyze(run):
    config = json.loads((run / "config.yaml").read_text(encoding="utf-8"))
    all_rows = [json.loads(line) for line in (run / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    verify_rows(all_rows, config)
    measured = [row for row in all_rows if not row["warmup"]]
    report = run / "report"
    report.mkdir(exist_ok=True)

    series = {}
    for name in ("prefill", "decode", "load"):
        selected = [row for row in measured if row["series"] == name]
        series[name] = []
        for level in sorted({row["level"] for row in selected}):
            rows = [row for row in selected if row["level"] == level]
            stats = load_summary(rows, config["slo"]) if name == "load" else summary(rows)
            series[name].append({"level": level, **stats})
        csv_rows(report / f"{name}.csv", series[name])

    cache = [{key: row.get(key) for key in ("id", "status", "ttft_s", "cached_tokens", "server_timings")}
             for row in measured if row["series"] == "cache"]
    speedup = [cache[0]["ttft_s"] / row["ttft_s"] for row in cache[1:]
               if cache[0]["status"] == row["status"] == "ok"]
    accepted = [row["level"] for row in series["load"] if row["slo_met"]]
    prefill = [row for row in series["prefill"] if row["valid"]]
    decode = [row for row in series["decode"] if row["valid"]]
    load = [row for row in series["load"] if row["valid"]]
    xx = np.array([row["level"] - 1 for row in decode])
    yy = [row["e2e_median"] for row in decode]
    slope, intercept = np.polyfit(xx, yy, 1) if len(xx) >= 2 else (None, None)
    result = {
        **series, "warmups": len(all_rows) - len(measured), "measured": len(measured),
        "failed": sum(row["status"] != "ok" for row in measured),
        "decode_fit": {"intercept_s": intercept, "slope_s": slope},
        "cache": cache, "cache_speedup": speedup,
        "max_tested_clients_within_slo": max(accepted, default=None), "slo": config["slo"],
    }
    dump(run / "metrics.json", result)

    if prefill:
        def prefill_plot(ax):
            x = [row["level"] for row in prefill]
            y = [row["ttft_median"] for row in prefill]
            error = [[row["ttft_median"] - row["ttft_min"] for row in prefill],
                     [row["ttft_max"] - row["ttft_median"] for row in prefill]]
            ax.errorbar(x, y, yerr=error, fmt="o-", capsize=4, color="#176482")
            ax.set_xticks(x)
        save_figure(report / "prefill.png", "Токены запроса", "TTFT, с", prefill_plot)

    if decode:
        def decode_plot(ax):
            ax.scatter(xx + 1, yy, color="#176482", label="Медианы")
            if slope is not None:
                ax.plot(xx + 1, intercept + slope * xx, color="#d87031", label="Линейная модель")
            ax.set_xticks(xx + 1)
            ax.legend()
        save_figure(report / "decode.png", "Токены ответа", "Полное время, с", decode_plot)

    if load:
        def load_plot(ax):
            points = [(row["tokens_per_s"], row["ttft_p90"], row["level"]) for row in load
                      if row["ttft_p90"] is not None]
            ax.plot([x for x, _, _ in points], [y for _, y, _ in points], "o-", color="#176482")
            for x, y, level in points:
                ax.annotate(f"c={level}", (x, y), xytext=(-6, 6) if level == 4 else (6, 6),
                            ha="right" if level == 4 else "left", textcoords="offset points")
            ax.margins(y=0.12)
            ax.axhline(config["slo"]["ttft_s"], ls="--", color="#d87031", label="Предел TTFT")
            ax.legend()
        save_figure(report / "load.png", "Выходные токены в секунду", "p90 TTFT, с", load_plot)
    return result


def log_analysis(run, result):
    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    with mlflow.start_run(run_id=meta["mlflow_run_id"]):
        mlflow.log_metrics({"measured_requests": result["measured"], "failed_requests": result["failed"]})
        for row in result["load"]:
            mlflow.log_metrics(
                {name: row[name] for name in ("tokens_per_s", "goodput", "ttft_p90", "tpot_median")
                 if row.get(name) is not None}, step=row["level"]
            )
        mlflow.log_artifacts(str(run / "report"), "report")
        mlflow.log_artifact(str(run / "metrics.json"), "run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--log", action="store_true")
    args = parser.parse_args()
    result = analyze(args.run)
    if args.log:
        log_analysis(args.run, result)
    print(f"Measured {result['measured']}, failed {result['failed']}, "
          f"maximum within SLO: {result['max_tested_clients_within_slo']}")
