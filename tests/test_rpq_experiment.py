import csv
import json
import weakref
from types import SimpleNamespace

import networkx as nx
import pytest

from project.experiments.regular_requests import experiment


def test_repeated_measurements_release_previous_answer():
    references = []

    def query(*args):
        assert all(reference() is None for reference in references)
        answer = {(10, 30)}
        references.append(weakref.ref(answer))
        return answer

    times = []
    result = experiment.measure(times, query, "a", None, {10}, {30}, run=3)
    assert result == {(10, 30)}
    assert len(times) == 3
    assert len(references) == 4  # One warmup and three measured calls.


@pytest.mark.parametrize("backend", ["scipy", "graphblas"])
@pytest.mark.parametrize("prepared", [False, True])
def test_experiment_writes_each_format_and_protects_results(
    tmp_path, monkeypatch, backend, prepared
):
    if backend == "graphblas":
        pytest.importorskip("graphblas")
    graph = nx.MultiDiGraph()
    graph.add_edge(10, 30, label="a")
    graph.add_edge(30, 70, label="b")
    loads = []
    edge_counts = []
    original_edge_count = graph.number_of_edges

    def count_edges():
        edge_counts.append(1)
        return original_edge_count()

    monkeypatch.setattr(graph, "number_of_edges", count_edges)

    def load(name):
        loads.append(name)
        return graph

    monkeypatch.setattr(experiment, "load_graph", load)
    path = experiment.run_experiment(
        "tiny",
        ["a", "a b"],
        [1, 3],
        repeats=1,
        output_dir=tmp_path,
        backend=backend,
        prepared=prepared,
        threads=2,
    )
    assert loads == ["tiny"]
    assert len(edge_counts) == 1
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24
    assert len({row["algorithm"] for row in rows}) == 6
    assert {row["edges"] for row in rows} == {"2"}
    assert {row["pairs"] for row in rows if row["sources"] == "3"} == {"1"}
    assert {row["backend"] for row in rows} == {backend}
    assert {row["prepared"] for row in rows} == {str(prepared)}
    assert {row["threads"] for row in rows} == {"2" if backend == "graphblas" else "1"}
    assert all(float(row["preparation_seconds"]) > 0 for row in rows) == prepared
    metadata = json.loads((tmp_path / "tiny_graph.json").read_text())
    assert metadata["label_frequencies"] == {"a": 1, "b": 1}
    with pytest.raises(FileExistsError):
        experiment.run_experiment("tiny", ["a"], [1], repeats=1, output_dir=tmp_path)


def test_full_source_set_is_measured_for_one_seed(tmp_path, monkeypatch):
    graph = nx.MultiDiGraph()
    graph.add_edge(10, 30, label="a")
    graph.add_edge(30, 70, label="a")
    monkeypatch.setattr(experiment, "load_graph", lambda _: graph)
    options = dict(
        graph_name="tiny",
        queries=["a"],
        source_counts=lambda n: [1, n],
        seeds=(42, 43, 44),
        repeats=3,
        prepared=True,
        output_dir=tmp_path,
    )
    path = experiment.run_experiment(**options)
    with path.open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 72  # Three small start sets and one full set, six variants.
    assert {row["seed"] for row in rows if row["sources"] == "3"} == {"42"}
    with pytest.raises(FileExistsError):
        experiment.run_experiment(**options)


@pytest.mark.parametrize("fail_after_first", [False, True])
def test_profile_runner_saves_cases_and_protects_results(
    tmp_path, monkeypatch, fail_after_first
):
    pytest.importorskip("graphblas")
    from project.experiments.regular_requests import profile_rpq

    graph = nx.MultiDiGraph()
    graph.add_edge(10, 30, label="a")
    graph.add_edge(30, 70, label="a")
    monkeypatch.setattr(profile_rpq, "load_graph", lambda _: graph)

    class InlinePool:
        def __init__(self, **options):
            assert options == {"max_workers": 1, "max_tasks_per_child": 1}
            self.calls = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, function, *args):
            self.calls += 1
            if fail_after_first and self.calls > 1:
                raise RuntimeError("worker failed")
            return SimpleNamespace(result=lambda: function(*args))

    monkeypatch.setattr(profile_rpq, "ProcessPoolExecutor", InlinePool)
    path = tmp_path / "profile.csv"
    if fail_after_first:
        with pytest.raises(RuntimeError, match="worker failed"):
            profile_rpq.profile_graphblas("tiny", "a*", 1, path, repeats=2)
    else:
        assert profile_rpq.profile_graphblas("tiny", "a*", 1, path, repeats=2) == path
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == (2 if fail_after_first else 24)
    assert {row["repeat"] for row in rows} == {"1", "2"}
    for count in {row["sources"] for row in rows}:
        assert (
            len({row["result_sha256"] for row in rows if row["sources"] == count}) == 1
        )
    with pytest.raises(FileExistsError):
        profile_rpq.profile_graphblas("tiny", "a*", 1, path, repeats=2)
