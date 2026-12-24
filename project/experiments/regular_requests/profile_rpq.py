"""GraphBLAS stage profiling in a fresh process for each configuration."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter

import cfpq_data

from project import graphblas_rpq, rpq
from project.experiments.regular_requests.experiment import load_graph


STAGES = ("prepare_seconds", "compute_seconds", "extract_seconds")


def _power():
    root = Path("/sys/devices/system/cpu/cpu0/cpufreq")
    paths = [
        root / name for name in ("scaling_governor", "energy_performance_preference")
    ]
    return {
        path.name: path.read_text().strip() if path.exists() else None for path in paths
    } | {
        "ac": {
            path.parent.name: path.read_text().strip()
            for path in Path("/sys/class/power_supply").glob("*/online")
        }
    }


def _profile_case(graph_name, regex, sources, variant, repeats, threads):
    environment = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "python-graphblas", "suitesparse-graphblas")
        },
        "source_sha256": {
            Path(module.__file__).name: hashlib.sha256(
                Path(module.__file__).read_bytes()
            ).hexdigest()
            for module in (graphblas_rpq, rpq)
        },
        "power_before": _power(),
    }
    graph = load_graph(graph_name)
    data = rpq.prepare_graph(graph)
    starts = cfpq_data.generate_multiple_source(graph, sources, seed=42)
    _, family, matrix_format, *front = variant.split("/")
    function = (
        graphblas_rpq.ms_bfs_based_rpq
        if family == "MS-BFS"
        else graphblas_rpq.tensor_based_rpq
    )
    options = {"matrix_format": matrix_format, "threads": threads}
    if front:
        options["front_format"] = front[0]
    function(regex, data, starts, set(), profile={}, **options)  # Warmup.
    rows = []
    for repeat in range(1, repeats + 1):
        stages = {}
        started = perf_counter()
        answer = function(regex, data, starts, set(), profile=stages, **options)
        seconds = perf_counter() - started
        rows.append(
            {
                "graph": graph_name,
                "nodes": len(graph),
                "regex": regex,
                "sources": sources,
                "seed": 42,
                "algorithm": variant,
                "matrix_format": matrix_format,
                "front_format": front[0] if front else None,
                "repeat": repeat,
                "seconds": seconds,
                "pairs": len(answer),
                "backend": "graphblas",
                "threads": threads,
                "prepared": True,
                **stages,
                "front_rows": stages.get("front_rows"),
                "other_seconds": seconds - sum(stages[stage] for stage in STAGES),
                "result_sha256": hashlib.sha256(
                    repr(sorted(answer)).encode()
                ).hexdigest(),
            }
        )
        del answer
    environment.update(
        power_after=_power(), finished_utc=datetime.now(timezone.utc).isoformat()
    )
    for row in rows:
        row["environment"] = json.dumps(environment, sort_keys=True)
    return rows


def profile_graphblas(graph_name, regex, sources, output, repeats=10, threads=8):
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new output file")
    if repeats < 2 or threads < 1:
        raise ValueError("Need at least two repeats and a positive thread count")
    nodes = len(load_graph(graph_name))
    if not 0 < sources <= nodes:
        raise ValueError("Source count must be between zero and |V|")
    variants = [
        f"GB{threads}/MS-BFS/{m}/{f}" for m, f in product(("csr", "csc"), repeat=2)
    ] + [f"GB{threads}/Tensor/{m}" for m in ("csr", "csc")]
    # One task per worker ensures fresh native state without worker CLI or temp files.
    output.parent.mkdir(parents=True, exist_ok=True)
    reference = {}
    with (
        output.open("x", newline="") as stream,
        ProcessPoolExecutor(max_workers=1, max_tasks_per_child=1) as pool,
    ):
        writer = None
        for count, variant in product(sorted({sources, nodes}), variants):
            print(f"Profiling S={count}, {variant}", flush=True)
            rows = pool.submit(
                _profile_case, graph_name, regex, count, variant, repeats, threads
            ).result()
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            stream.flush()  # Preserve completed cases if a later worker fails.
            for row in rows:
                if row["result_sha256"] != reference.setdefault(
                    count, row["result_sha256"]
                ):
                    raise AssertionError(f"Different answers for {count} sources")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", default="eclass")
    parser.add_argument("--regex", default="subClassOf type")
    parser.add_argument("--sources", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    profile_graphblas(
        args.graph, args.regex, args.sources, args.output, args.repeats, args.threads
    )
