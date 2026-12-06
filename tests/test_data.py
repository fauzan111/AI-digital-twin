import tarfile
from contextlib import closing
from pathlib import Path

import pytest
import torch
from third_party.datanetAPI import DatanetAPI, Sample

from twin.data import SampleProvenance, tensorize_sample


def test_tensorize_three_node_sample(three_node_sample: Sample):
    provenance = SampleProvenance("fixture", "three-nodes", 0)
    data = tensorize_sample(three_node_sample, provenance=provenance)

    assert data.provenance.sample_id == ("fixture", "three-nodes", 0)
    assert data.flow_ids == ((0, 2, 0), (0, 2, 2), (1, 2, 0), (2, 1, 0))
    assert data.link_ids == ((0, 1), (1, 0), (1, 2), (2, 1))
    assert data.queue_ids == (
        (0, 1, 0),
        (1, 0, 0),
        (1, 0, 1),
        (1, 0, 2),
        (1, 2, 0),
        (1, 2, 1),
        (1, 2, 2),
        (2, 1, 0),
    )
    assert data.link_scheduling_policy == ("FIFO", "WFQ", "WFQ", "FIFO")
    assert data.flow_tos.tolist() == [2, 0, 1, 1]
    assert data.queue_links.tolist() == [0, 1, 1, 1, 2, 2, 2, 3]
    assert data.queue_buffer_bits.tolist() == [6400, 1600, 3200, 6400, 1600, 3200, 6400, 6400]
    assert data.queue_weight.tolist() == [0, 80, 15, 5, 80, 15, 5, 0]
    assert data.path_links.tolist() == [[0, 2], [0, 2], [2, -1], [3, -1]]
    assert data.path_queues.tolist() == [[0, 6], [0, 4], [5, -1], [7, -1]]
    assert data.path_mask.tolist() == [[True, True], [True, True], [True, False], [True, False]]
    assert data.delay_mask.tolist() == [True, True, False, False]
    assert data.mean_delay.tolist() == [0.25, 0.5, 0, 0]
    torch.testing.assert_close(data.link_utilization(), torch.tensor([0.3, 0.0, 0.3, 0.0125]))
    torch.testing.assert_close(data.transmission_delay(), torch.tensor([0.15, 0.15, 0.05, 0.025]))

    three_node_sample.get_topology_object()[0][1][0]["bandwidth"] = 9999
    three_node_sample.get_srcdst_traffic(0, 2)["Flows"][0]["SizeDistParams"]["AvgPktSize"] = 50
    assert data.link_capacity_bits_per_time_unit[0].item() == 1000
    assert data.distributions[0].size_parameters["AvgPktSize"] == 100


def test_rejects_ambiguous_parallel_links(three_node_sample: Sample):
    three_node_sample.get_topology_object().add_edge(0, 1, bandwidth=1234)

    with pytest.raises(ValueError, match="parallel directed links"):
        tensorize_sample(three_node_sample, provenance=SampleProvenance("fixture", "three-nodes", 0))


def test_rejects_misaligned_labels(three_node_sample: Sample):
    three_node_sample.get_srcdst_performance(0, 2)["Flows"].pop(0)

    with pytest.raises(ValueError, match="Mismatched traffic and performance flow counts"):
        tensorize_sample(three_node_sample, provenance=SampleProvenance("fixture", "three-nodes", 0))


@pytest.mark.data
def test_real_training_sample():
    train_root = Path(__file__).resolve().parents[1] / "data" / "raw" / "all_mixed" / "train"
    if not train_root.is_dir():
        pytest.skip("RouteNet-Fermi All Mixed training data is unavailable")
    with closing(iter(DatanetAPI(str(train_root)))) as samples:
        sample = next(samples)
        archive_path = Path(sample.data_set_file)
        archive = archive_path.relative_to(train_root).as_posix()
        # Verify that the first decoded sample also came from the first on-disk record.
        with tarfile.open(archive_path) as shard:
            member_root = shard.next().name
            for file_name, decoded_line, ending in (
                ("stability.txt", sample._status_line, 1),
                ("traffic.txt", sample._traffic_line, 1),
                ("simulationResults.txt", sample._results_line, 2),
            ):
                with shard.extractfile(f"{member_root}/{file_name}") as raw_file:
                    assert raw_file.readline().decode()[:-ending] == decoded_line
        data = tensorize_sample(sample, provenance=SampleProvenance("train", archive, 0))

    assert sample.get_network_size() == 10
    assert len(data.flow_ids) == 90
    assert data.delay_mask.any()
    assert torch.equal(data.path_links[data.path_mask], data.queue_links[data.path_queues[data.path_mask]])
    assert torch.isfinite(data.link_utilization()).all()
    assert (data.transmission_delay() > 0).all()
