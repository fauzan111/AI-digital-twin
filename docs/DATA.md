# All Mixed data

## First conversion slice

The input to `twin.data.tensorize_sample` is one decoded RouteNet-Fermi All Mixed
sample. The caller supplies the split, split-relative archive path and zero-based
record ordinal in the archive. Each flow is identified within its sample by its
source, destination and ordinal within that pair. The route is an ordered list
of directed hops. Each hop uses the egress queue on its source node's outgoing
link, selected by the flow's ToS class. A FIFO mapping of `0,1,2` sends all three
classes to one queue. A mapping of `0;1;2` assigns the classes to separate queues.
For variable-length paths the converter pads link and queue indices with `-1`
and supplies a boolean mask for the valid hops.

| Quantity | Convention |
| --- | --- |
| Link capacity | Bits per simulator time unit |
| Flow bandwidth and packet rate | Bits and packets per simulator time unit, respectively |
| Packet size | Bits |
| Mean delay target | Simulator time units |
| Queue buffer sizes | Bits |
| Scheduling weights | Values from the topology configuration |

The vendored reader obtains `AvgBw` and `PktsGen` from simulator results and rescales
bandwidth by 1,000. Traffic distribution parameters come from the traffic configuration.
Verify how the lab and what-if inputs supply equivalent traffic descriptors before
using the result-derived fields for inference. Mean delay is a separate target
with a mask for missing or unusable labels.

To check transmission delay for a fixed packet size, divide its size by the
capacity of each directed link on the route and sum the results. The sum is in
simulator time units. Lab time scaling will be validated with the single-bottleneck
pilot in M5.

Manual smoke checks converted one sample from each split.

| Sample | Nodes | Directed links | Egress queues | Active flows |
| --- | ---: | ---: | ---: | ---: |
| Train | 10 | 26 | 66 | 90 |
| Validation | 150 | 668 | 1,750 | 22,350 |
| Test | 300 | 1,700 | 4,176 | 89,700 |

Run the data tests with `make test`. The real-sample test uses the locally
extracted dataset.

## Dataset census

Run the census from the project root. It streams the raw archives through the
tensor converter and records archive-level reconciliation, feature ranges,
delay histograms, and split overlap in JSON.

```bash
.venv/bin/python -m twin.census --workers 4 --output runs/m1-census.json
```

Every raw row marked stable in `stability.txt` produced one decoded sample with
its original record index. No archive had unaccounted rows or a read or
conversion failure.

| Split | Archives | Stable raw rows | Decoded samples | Active flows | Valid delay labels | Masked labels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 474 | 11,763 | 11,763 | 1,058,670 | 1,058,667 | 3 |
| Validation | 25 | 25 | 25 | 1,145,450 | 1,145,450 | 0 |
| Test | 44 | 878 | 878 | 36,100,940 | 36,100,934 | 6 |

Each training archive reported a short optional `linkUsage.txt` stream, for
474 advisories. The converter's inputs do not depend on this optional telemetry.
Validation and test had no reader issues.

### Observed features and delay

| Feature per flow, link or queue | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Generated traffic (bits per time unit) | 79.354–4,187.88 | 72.413–4,339.97 | 70.693–4,433.25 |
| Link capacity (bits per time unit) | 10,000–40,000 | 40,000–2,500,000 | 25,000–2,500,000 |
| Queue buffer (bits) | 8,000–64,000 | 8,000–64,000 | 8,000–64,000 |
| Route length (hops) | 1–6 | 1–9 | 1–10 |
| Offered link utilization | 0–2.371 | 0.038–1.453 | 0–1.921 |

The observed traffic distributions were constant-rate, exponential interarrival
and on-off in every split. FIFO, strict priority, WFQ and DRR all appeared.
Offered utilization exceeded 1 in all splits. The queueing baselines will need
to report their coverage on those links.

| Valid per-flow mean delay | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Minimum | 0.02008 | 0.000341 | 0.000328 |
| Median, approximate | 0.1086 | 0.009021 | 0.01096 |
| p95, approximate | 0.5706 | 0.03207 | 0.05486 |
| p99, approximate | 3.305 | 0.1197 | 0.2258 |
| Maximum | 8,945.45 | 2.158 | 15.24 |

Delay values use native simulator time units. The percentile calculation uses
geometric midpoints of histogram bins with a 1.05 ratio between boundaries.
The census uses the existing delay mask and retains the valid long-delay tail.

## Split overlap

SHA-256 hashes found no byte-identical compressed archives across the official
splits. Comparing sorted directed links by node ID found
seven distinct connectivities in train, five in validation and ten in test,
with none shared across splits. This comparison ignores link capacity, queue
configuration and other attributes. The 22 test folders include repeated
connectivities. The cross-split exact directed-isomorphism check also found
zero matches when node labels were allowed to differ.

## Reading a split

`twin.data.iter_split(dataset_root, split, report=report)` streams the split in
sorted archive-path order. Point `dataset_root` at `data/raw/all_mixed` and pass
a fresh `twin.data.SplitReadReport()`. Use `archives` with split-relative paths
to select a subset. Sample IDs keep their original archive row numbers after
skips. The report records the selected archives, yielded sample count, issues
and whether iteration reached the end. An exhausted report can still include
skipped records or unreadable archives. Inspect its issues before using the
resulting samples for training.

## Batching

`twin.batch.collate_samples` concatenates a sequence of converted samples. Entity
IDs stay local to each graph. The batch carries graph membership for every
flow, link and queue, plus provenance for every graph. Path and queue-to-link
indices address the concatenated tensors. Padding keeps its `-1` sentinel and
false mask. The tests compare utilization and transmission delay against the
same samples processed separately.

## Caching a split

`twin.cache.build_split_cache` converts selected source archives into versioned
PyTorch shards. `twin.cache.iter_cached_split` reloads the published split without
opening the raw dataset. The manifest records the source dataset, archive
selection, sample counts and reader issues. Use a separate cache directory for a
subset so the trial does not replace the manifest for a complete split.

```python
from twin.cache import build_split_cache, iter_cached_split

cache_root = "data/cache/smoke"
build_split_cache(
    "data/raw/all_mixed",
    cache_root,
    "validation",
    archives=["ch22-validation-scheduling-topo-100-20/results_400-2000_4_4.tar.gz"],
    samples_per_shard=1,
)
sample = next(iter_cached_split(cache_root, "validation"))
print(sample.provenance.sample_id, len(sample.flow_ids))
```

The builder publishes the manifest after all its shards are written. The
default build rejects source read or conversion errors and leaves the previous
published cache in place. Unstable records and optional telemetry advisories
appear in the manifest. Set `allow_partial=True` to publish a snapshot with
source errors recorded.

Previous generations remain on disk so active readers can finish. An interruption
at publication can also leave an unreferenced generation. The loader follows
the manifest to the published generation. Rebuild after changing source archives
or topology and routing files. Start with one sample per shard for the largest
test topologies to limit memory use.

A local cold build and reload matched every sample field across 25 training
samples and one validation sample. It also preserved the training archive's
optional telemetry advisory.

[UPC dataset documentation](https://github.com/BNN-UPC/NetworkModelingDatasets/blob/master/datasets_v6/README.md) ·
[Official All Mixed converter](https://github.com/BNN-UPC/RouteNet-Fermi/blob/main/all_mixed/data_generator.py) ·
[BNNetSimulator topology example](https://github.com/BNN-UPC/BNNetSimulator/blob/main/quickstart.ipynb)
