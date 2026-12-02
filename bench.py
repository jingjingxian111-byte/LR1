"""Run the predeclared LR1 experiment against a locally managed llama-server."""

import argparse
import asyncio
import ctypes
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
import mlflow
import yaml

from client import PromptBuilder, Request, make_client, timed_chat, timings
from prepare_data import source_text

ROOT = Path(__file__).resolve().parent
GGUF_HASH = "2fde00ce69dd4899c70d020845e2638353015bba0fdf161b3eb965f2bca4464e"
MODEL_REVISION = "ae44f08e1392f39c0e474af10c3ff8355c8b6688"
LIMITS = {"ttft_s": 12, "tpot_s": 0.25}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def utc():
    return datetime.now(timezone.utc).isoformat()


def git(args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def plan():
    for series, levels, repeats in [
        ("prefill", [(length, length, 16) for length in (128, 512, 1024, 2048, 4096)], 5),
        ("cache", [(2048, 2048, 16)], 3),
        ("decode", [(length, 1024, length) for length in (16, 64, 256, 1024)], 5),
        ("load", [(clients, 1024, 128) for clients in (1, 2, 4)], 16),
    ]:
        for level, inputs, outputs in levels:
            requests = [
                Request(f"Warmup-{series}-{level}", series, level, inputs, outputs,
                        cache=series == "cache", warmup=True)
            ]
            requests.extend(
                Request(f"LR1-{series}-{level}-{i:02d}", series, level, inputs, outputs,
                        cache=series == "cache", offset=2500 * (i + 1) if series == "load" else 0)
                for i in range(repeats)
            )
            yield series, level, requests


def command_for(server, model_path, endpoint, slots):
    url = httpx.URL(endpoint["base_url"])
    return [
        str(server), "-m", str(model_path), "--alias", endpoint["model"],
        "--host", url.host, "--port", str(url.port),
        "-c", "16384", "-np", str(slots), "-t", "8", "-tb", "8",
        "-ngl", "0", "--cache-type-k", "f16", "--cache-type-v", "f16",
        "--no-kv-unified", "--metrics", "--jinja",
    ]


@contextmanager
def server_process(command, base_url, log):
    with log.open("wb") as stream:
        process = subprocess.Popen(
            command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        try:
            with httpx.Client(timeout=2, trust_env=False) as http:
                for _ in range(120):
                    if process.poll() is not None:
                        raise RuntimeError(f"server exited {process.returncode}, see {log}")
                    try:
                        if http.get(base_url.removesuffix("/v1") + "/health").is_success:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(1)
                else:
                    raise TimeoutError(f"server did not become ready, see {log}")
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


async def group(client, model, series, level, requests, builder, output):
    concurrency = level if series == "load" else 1
    prepared = iter(
        (request, builder.build(request, "Cache-Austen-2048" if series == "cache" and not request.warmup else None))
        for request in requests
    )
    warmup, messages = next(prepared)
    # Assemble all measured prompts before starting wall-clock timing for the level.
    queue = iter(list(prepared))

    async def store(request, messages):
        row = await timed_chat(client, model, request, messages)
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()
        print(request.id, row["status"], round(row.get("e2e_s", 0), 3),
              row.get("error", ""), flush=True)
        return row

    async def worker():
        for request, messages in queue:
            await store(request, messages)

    await store(warmup, messages)
    await asyncio.gather(*(worker() for _ in range(concurrency)))


async def run_phase(endpoint, book, groups, output, checks_path):
    address, model = endpoint["base_url"], endpoint["model"]
    builder = PromptBuilder(address, book)
    try:
        async with make_client(address) as client:
            if checks_path:
                request = Request("Check-64", "check", 0, 128, 64)
                messages = builder.build(request)
                first = await timed_chat(client, model, request, messages)
                second = await timed_chat(client, model, request, messages)
                arithmetic = timings(0, 0.4, 2.4, 101)
                checks = {"arithmetic": arithmetic, "length_64": [first, second],
                          "same_temperature_0_text": first["text"] == second["text"]}
                dump(checks_path, checks)
                if any(row["status"] != "ok" for row in (first, second)):
                    raise RuntimeError("64-token preflight failed: " + str(first.get("error")))
            for series, level, requests in groups:
                await group(client, model, series, level, requests, builder, output)
    finally:
        builder.http.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model-file", type=Path, required=True)
    args = parser.parse_args()
    if git(["status", "--porcelain"]):
        raise SystemExit("uncommitted changes: the final run is impossible")
    server, model_file = args.server.resolve(strict=True), args.model_file.resolve(strict=True)
    if file_hash(model_file) != GGUF_HASH:
        raise SystemExit("GGUF SHA-256 mismatch")
    manifest = json.loads((ROOT / "data/manifest.json").read_text(encoding="utf-8"))
    data_record = manifest["datasets"][0]["files"][0]
    data = (ROOT / data_record["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != data_record["sha256"]:
        raise SystemExit("source text SHA-256 mismatch")
    book = source_text(data)
    endpoint = yaml.safe_load((ROOT / "endpoint.yaml").read_text(encoding="utf-8"))
    groups = list(plan())
    commands = {n: command_for(server, model_file, endpoint, n) for n in (1, 4)}
    run_id = datetime.now(timezone.utc).strftime("lr1_%Y%m%dT%H%M%S%fZ")
    run = ROOT / "runs" / run_id
    run.mkdir(parents=True)
    dump(run / "config.yaml", {**endpoint, "slo": LIMITS, "server_commands": commands,
                              "requests": [vars(req) for _, _, group in groups for req in group]})
    metadata = {
        "run_id": run_id, "lab": "lr1", "series": "cpu_profile",
        "commit": git(["rev-parse", "HEAD"]), "status": "running", "started_at": utc(),
        "model": endpoint["model"], "model_revision": MODEL_REVISION, "format": "GGUF Q4_K_M",
        "model_sha256": GGUF_HASH, "weight_file_bytes": model_file.stat().st_size,
        "text_sha256": data_record["sha256"], "python": sys.version, "os": platform.platform(),
        "device": "CPU", "processor": platform.processor(), "threads": 8,
        "versions": {lib: importlib.metadata.version(lib) for lib in ("openai", "httpx", "mlflow")},
        "server_version": subprocess.run([str(server), "--version"], text=True, capture_output=True,
                                         check=True).stderr.strip(),
    }
    if os.name == "nt":
        # Windows MEMORYSTATUSEX stores ullTotalPhys after two DWORDs.
        memory = (ctypes.c_uint64 * 8)()
        memory[0] = ctypes.sizeof(memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
            metadata["ram_bytes"] = memory[1]
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    experiment = mlflow.get_experiment_by_name("lr1")
    experiment_id = (experiment.experiment_id if experiment else
                     mlflow.create_experiment("lr1", artifact_location="./mlruns/lr1"))
    print(run, flush=True)
    with mlflow.start_run(experiment_id=experiment_id, run_name=run_id) as tracked:
        metadata["mlflow_run_id"] = tracked.info.run_id
        dump(run / "metadata.json", metadata)
        mlflow.set_tags({key: metadata[key] for key in ("lab", "series", "commit", "model")})
        mlflow.log_params({**endpoint, "context": 16384, "threads": 8, **LIMITS})
        try:
            with (run / "results.jsonl").open("w", encoding="utf-8") as output:
                for slots, selected in [(1, groups[:-3]), (4, groups[-3:])]:
                    with server_process(commands[slots], endpoint["base_url"], run / f"server_{slots}.log"):
                        asyncio.run(run_phase(
                            endpoint, book, selected, output, run / "checks.json" if slots == 1 else None
                        ))
            metadata["status"] = "completed"
        except BaseException:
            import traceback
            metadata["status"] = "failed"
            (run / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            raise
        finally:
            metadata["ended_at"] = utc()
            dump(run / "metadata.json", metadata)
            mlflow.log_artifacts(str(run), "run")


if __name__ == "__main__":
    main()
