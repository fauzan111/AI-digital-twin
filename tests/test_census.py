from twin.census import _overlap


def test_topology_overlap_distinguishes_labeled_and_isomorphic_directed_graphs():
    root_topologies = {
        "train": {"a": ((0, 1), (1, 2))},
        "validation": {"b": ((1, 0), (2, 1)), "c": ((0, 1), (0, 2))},
        "test": {"a": ((0, 1), (1, 2))},
    }
    archives = {"train": [{"sha256": "raw"}], "validation": [], "test": [{"sha256": "raw"}]}
    results = _overlap(root_topologies, archives)
    assert results["train:validation"] == {
        "shared_archive_sha256": [],
        "shared_labeled_topology_sha256": [],
        "directed_isomorphic_topology_pairs": [["a", "b"]],
    }
    assert results["train:test"] == {
        "shared_archive_sha256": ["raw"],
        "shared_labeled_topology_sha256": ["a"],
        "directed_isomorphic_topology_pairs": [["a", "a"]],
    }
