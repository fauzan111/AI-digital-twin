import io
import tarfile
from contextlib import closing
from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from third_party.datanetAPI import DatanetAPI, DatanetException

from twin.census import run_census
from twin.data import SplitReadReport, iter_split

_EMPTY_RESULT = "0,0,0,-1,-1,-1,-1,-1,-1,-1,-1"
_FLOW_RESULT = "1,10,0,0.25,0,0,0,0,0,0,0"
_FLOW_TRAFFIC = "1,1000,10,0,100,0"
_FLOW_TRAFFIC_ROW = f"1000|-1;{_FLOW_TRAFFIC};{_FLOW_TRAFFIC};-1;\n"
_RESULT_ROW = f"20,0,0.25|{_EMPTY_RESULT};{_FLOW_RESULT};{_FLOW_RESULT};{_EMPTY_RESULT};\n"
_INPUT_ROW = "0;graph.gml;route.txt\n"
_STATUS_ROW = "1;OK;\n"


@pytest.fixture
def topology_root(tmp_path: Path) -> Path:
    topology = tmp_path / "train" / "topology"
    (topology / "graphs").mkdir(parents=True)
    (topology / "routings").mkdir()
    graph = nx.MultiDiGraph()
    for node in (0, 1):
        graph.add_node(
            node,
            levelsQoS=1,
            schedulingPolicy="FIFO",
            schedulingWeights="-",
            bufferSizes=6400,
            tosToQoSqueue="0,1,2",
        )
    graph.add_edge(0, 1, port=0, bandwidth=10000)
    graph.add_edge(1, 0, port=0, bandwidth=10000)
    nx.write_gml(graph, topology / "graphs" / "graph.gml")
    (topology / "routings" / "route.txt").write_text("-1,0,\n0,-1,\n")
    (topology / "routings" / "loop.txt").write_text("-1,0,\n0,0,\n")
    return topology


def _write_archive(path: Path, count: int, **overrides: list[str]) -> None:
    streams = {
        "simulationResults.txt": [_RESULT_ROW] * count,
        "traffic.txt": [_FLOW_TRAFFIC_ROW] * count,
        "stability.txt": [_STATUS_ROW] * count,
        "input_files.txt": [_INPUT_ROW] * count,
        **overrides,
    }
    with tarfile.open(path, "w:gz") as archive:
        folder = tarfile.TarInfo("records")
        folder.type = tarfile.DIRTYPE
        archive.addfile(folder)
        for name, lines in streams.items():
            payload = "".join(lines).encode()
            member = tarfile.TarInfo(f"records/{name}")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


def test_archive_selection_preserves_legacy_default_and_filters(topology_root: Path):
    for name in ("a.tar.gz", "b.tar.gz"):
        _write_archive(topology_root / name, count=1)
    reader = DatanetAPI(
        str(topology_root.parent), intensity_values=np.array([500, 2000]), topology_sizes=np.array([2])
    )
    archives = sorted(reader.get_available_files())
    reader.set_files_to_process([archives[1]])
    assert [Path(sample.data_set_file).name for sample in reader] == ["b.tar.gz"]
    reader.set_files_to_process([])
    assert [Path(sample.data_set_file).name for sample in reader] == ["a.tar.gz", "b.tar.gz"]
    with pytest.raises(DatanetException):
        reader.set_files_to_process([list(archives[0])])
    with pytest.raises(DatanetException):
        reader.set_files_to_process([(str(topology_root), "missing.tar.gz")])


def test_physical_records_survive_skips_and_errors(topology_root: Path):
    archive = topology_root / "records.tar.gz"
    traffic = [_FLOW_TRAFFIC_ROW] * 7
    traffic[2] = _FLOW_TRAFFIC_ROW.replace(_FLOW_TRAFFIC, f"{_FLOW_TRAFFIC}:{_FLOW_TRAFFIC}", 1)
    traffic[5] = _FLOW_TRAFFIC_ROW.replace(_FLOW_TRAFFIC, _FLOW_TRAFFIC[:-1] + "9", 1)
    status = [_STATUS_ROW, "1;FAILED;\n", _STATUS_ROW, "\n", _STATUS_ROW, _STATUS_ROW, _STATUS_ROW]
    inputs = [_INPUT_ROW] * 7
    inputs[4] = "0;graph.gml;loop.txt\n"
    _write_archive(
        archive,
        count=7,
        **{"traffic.txt": traffic, "stability.txt": status, "input_files.txt": inputs},
    )
    report = SplitReadReport()
    samples = list(iter_split(topology_root.parent.parent, "train", report=report))

    assert [sample.provenance.sample_id for sample in samples] == [
        ("train", "topology/records.tar.gz", 0),
        ("train", "topology/records.tar.gz", 6),
    ]
    assert [(issue.record_index, issue.kind) for issue in report.issues] == [
        (1, "unstable_record"),
        (2, "record_error"),
        (3, "record_error"),
        (4, "record_error"),
        (5, "tensor_error"),
    ]
    assert "Mismatched traffic and performance flow counts" in report.issues[1].message
    assert "Blank stability record" in report.issues[2].message
    assert "Routing loop" in report.issues[3].message
    assert all(issue.archive == "topology/records.tar.gz" for issue in report.issues)
    assert report.selected_archives == ("topology/records.tar.gz",)
    assert report.yielded_samples == 2
    assert report.exhausted


def test_reports_required_stream_truncation_and_unreadable_archive(topology_root: Path):
    _write_archive(topology_root / "a-short.tar.gz", count=2, **{"traffic.txt": [_FLOW_TRAFFIC_ROW]})
    (topology_root / "b-unreadable.tar.gz").write_bytes(b"not gzip")
    _write_archive(topology_root / "c-good.tar.gz", count=1)
    report = SplitReadReport()
    samples = list(iter_split(topology_root.parent.parent, "train", report=report))

    assert [(sample.provenance.archive, sample.provenance.sample_index) for sample in samples] == [
        ("topology/a-short.tar.gz", 0),
        ("topology/c-good.tar.gz", 0),
    ]
    assert [(issue.archive, issue.record_index, issue.kind) for issue in report.issues] == [
        ("topology/a-short.tar.gz", 1, "archive_error"),
        ("topology/b-unreadable.tar.gz", None, "archive_error"),
    ]
    assert "traffic.txt ended early" in report.issues[0].message
    assert report.exhausted


def test_optional_short_stream_retains_valid_records(topology_root: Path):
    _write_archive(
        topology_root / "short-optional.tar.gz",
        count=2,
        **{"flowSimulationResults.txt": [], "linkUsage.txt": []},
    )
    report = SplitReadReport()
    samples = list(iter_split(topology_root.parent.parent, "train", report=report))

    assert [sample.provenance.sample_index for sample in samples] == [0, 1]
    assert all(sample.mean_delay.tolist() == [0.25, 0.25] for sample in samples)
    assert [(issue.record_index, issue.kind) for issue in report.issues] == [
        (0, "optional_stream_short"),
        (0, "optional_stream_short"),
    ]
    assert "flowSimulationResults.txt ended early" in report.issues[0].message
    assert "linkUsage.txt ended early" in report.issues[1].message


def test_missing_optional_labels_report_multiflow_record(topology_root: Path):
    multiflow_traffic = _FLOW_TRAFFIC_ROW.replace(_FLOW_TRAFFIC, f"{_FLOW_TRAFFIC}:{_FLOW_TRAFFIC}", 1)
    multiflow_result = f"{_EMPTY_RESULT};{_FLOW_RESULT}:{_FLOW_RESULT};{_FLOW_RESULT};{_EMPTY_RESULT};\n"
    _write_archive(
        topology_root / "short-flows.tar.gz",
        count=3,
        **{
            "flowSimulationResults.txt": [multiflow_result],
            "traffic.txt": [multiflow_traffic, multiflow_traffic, _FLOW_TRAFFIC_ROW],
        },
    )
    report = SplitReadReport()
    samples = list(iter_split(topology_root.parent.parent, "train", report=report))

    assert [(sample.provenance.sample_index, len(sample.flow_ids)) for sample in samples] == [(0, 3), (2, 2)]
    assert [(issue.record_index, issue.kind) for issue in report.issues] == [
        (1, "optional_stream_short"),
        (1, "record_error"),
    ]


def test_subset_and_early_close_report(topology_root: Path):
    for name in ("a.tar.gz", "b.tar.gz"):
        _write_archive(topology_root / name, count=2)
    report = SplitReadReport()
    root = topology_root.parent.parent
    assert list(iter_split(root, "train", report=report, archives=[])) == []
    assert report.exhausted
    assert report.selected_archives == ()

    with closing(iter_split(root, "train", report=report, archives=["topology/b.tar.gz"])) as samples:
        assert next(samples).provenance.sample_id == ("train", "topology/b.tar.gz", 0)
    assert report.yielded_samples == 1
    assert report.selected_archives == ("topology/b.tar.gz",)
    assert not report.exhausted
    with pytest.raises(ValueError, match="Unknown split-relative archive"):
        list(iter_split(root, "train", report=report, archives=["a.tar.gz"]))


def test_census_reconciles_status_and_decoded_quantities(topology_root: Path):
    _write_archive(
        topology_root / "fixture.tar.gz",
        count=4,
        **{
            "stability.txt": [_STATUS_ROW, "1;FAILED;\n", "\n", _STATUS_ROW],
            "linkUsage.txt": [],
        },
    )
    observed = run_census(topology_root.parent.parent, splits=("train",))["splits"]["train"]
    assert observed["raw_status_records"] == 4
    assert observed["raw_status_counts"] == {"stable": 2, "unstable": 1, "blank": 1}
    assert observed["reader_issue_counts"] == {
        "optional_stream_short": 1,
        "unstable_record": 1,
        "record_error": 1,
    }
    assert observed["unaccounted_raw_ordinals"] == 0
    assert observed["decoded_without_stable_status"] == 0
    assert observed["counts"] == {
        "samples": 2,
        "active_flows": 4,
        "valid_delay_labels": 4,
        "masked_delay_labels": 0,
        "directed_links": 4,
        "egress_queues": 4,
    }
    assert observed["traffic_models_by_active_flow"] == {"DETERMINISTIC_T": 4}
    assert observed["scheduling_policies_by_directed_link"] == {"FIFO": 4}
    assert observed["feature_ranges"]["route_hops"] == {"count": 4, "minimum": 1, "maximum": 1}
    delay = observed["valid_mean_delay"]
    assert delay["minimum"] == delay["maximum"] == delay["mean"] == 0.25
    assert sum(delay["log_histogram_counts"].values()) == 4
    assert delay["approximate_percentiles"]["p50"] == pytest.approx(0.25, rel=0.025)


@pytest.mark.data
@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_real_split_provenance(split: str):
    root = Path(__file__).resolve().parents[1] / "data" / "raw" / "all_mixed"
    split_root = root / split
    if not split_root.is_dir():
        pytest.skip("RouteNet-Fermi All Mixed data is unavailable")
    archive = min(split_root.rglob("*.tar.gz"), key=lambda path: path.stat().st_size)
    archive_id = archive.relative_to(split_root).as_posix()
    report = SplitReadReport()
    with closing(iter_split(root, split, report=report, archives=[archive_id])) as samples:
        data = next(samples)
    assert data.provenance.sample_id == (split, archive_id, 0)
    assert data.flow_ids and data.delay_mask.any()
    assert all(issue.kind == "optional_stream_short" for issue in report.issues)
