import networkx as nx
import numpy as np
import pytest
from third_party.datanetAPI import Sample, SizeDist, TimeDist


def _traffic(bits: float, packets: float, tos: int) -> dict:
    return {
        "AvgBw": bits,
        "PktsGen": packets,
        "ToS": str(tos),
        "TimeDist": TimeDist.DETERMINISTIC_T,
        "TimeDistParams": {"EqLambda": bits, "AvgPktsLambda": packets},
        "SizeDist": SizeDist.DETERMINISTIC_S,
        "SizeDistParams": {"AvgPktSize": 100.0},
    }


@pytest.fixture
def three_node_sample() -> Sample:
    graph = nx.MultiDiGraph()
    graph.add_node(
        1,
        levelsQoS=3,
        schedulingPolicy="WFQ",
        bufferSizes="1600,3200,6400",
        schedulingWeights="80,15,5",
        tosToQoSqueue="0;1;2",
    )
    for node in (2, 0):
        graph.add_node(
            node,
            levelsQoS=1,
            schedulingPolicy="FIFO",
            bufferSizes=6400,
            schedulingWeights="-",
            tosToQoSqueue="0,1,2",
        )
    graph.add_edge(2, 1, bandwidth=4000)
    graph.add_edge(1, 2, bandwidth=2000)
    graph.add_edge(0, 1, bandwidth=1000)
    graph.add_edge(1, 0, bandwidth=8000)

    traffic = np.empty((3, 3), dtype=object)
    performance = np.empty((3, 3), dtype=object)
    routes = np.empty((3, 3), dtype=object)
    for src, dst in np.ndindex(3, 3):
        traffic[src, dst] = {"Flows": []}
        performance[src, dst] = {"Flows": []}
        routes[src, dst] = None
    traffic[0, 2]["Flows"] = [_traffic(100, 1, 2), _traffic(0, 0, 0), _traffic(200, 2, 0)]
    performance[0, 2]["Flows"] = [{"AvgDelay": 0.25, "PktsDrop": 0}, {}, {"AvgDelay": 0.5, "PktsDrop": 0}]
    routes[0, 2] = [0, 1, 2]
    traffic[1, 2]["Flows"] = [_traffic(300, 3, 1)]
    performance[1, 2]["Flows"] = [{"AvgDelay": 0.2, "PktsDrop": 3}]
    routes[1, 2] = [1, 2]
    traffic[2, 1]["Flows"] = [_traffic(50, 0.5, 1)]
    performance[2, 1] = None
    routes[2, 1] = [2, 1]

    sample = Sample()
    sample._set_topology_object(graph)
    sample._set_traffic_matrix(traffic)
    sample._set_performance_matrix(performance)
    sample._set_routing_matrix(routes)
    return sample
