import pandas as pd

from project.experiments.regular_requests.plot_results import (
    summarize,
    with_shared_full_sources,
    plot_data,
)


def test_full_source_point_is_shared_only_in_figures(tmp_path):
    rows = [
        {
            "graph": "tiny",
            "nodes": 3,
            "regex": "a",
            "seed": seed,
            "sources": sources,
            "algorithm": algorithm,
            "repeat": repeat,
            "seconds": 0.1 * repeat,
        }
        for seed, sources in [(42, 1), (42, 3), (43, 1)]
        for algorithm in ["MS-BFS/csr/csr", "Tensor/csr"]
        for repeat in [1, 2]
    ]
    data = pd.DataFrame(rows)
    summary = summarize(data)
    expanded = with_shared_full_sources(summary)
    shared = expanded.loc[expanded["full_sources_shared"]]
    assert len(summary) == 6 and len(expanded) == 8
    assert set(shared.seed) == {43} and set(shared.sources) == {3}
    assert shared["count"].eq(2).all()
    result = plot_data(data, tmp_path)
    saved = pd.read_csv(tmp_path / "summary.csv")
    assert len(result) == len(saved) == 6
    assert not ((saved.seed == 43) & (saved.sources == 3)).any()
    assert len(list(tmp_path.glob("*_hist.png"))) == 3
