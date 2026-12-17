## Context

See proposal.md - Why. Current plugin shuffle, from the code in this repo:

- `spark.cudf.shuffle.mode` accepts `UCX` and `MULTITHREADED`.
- UCX: `RapidsCachingWriter` keeps contiguous GPU tables in a buffer catalog; `RapidsShuffleServer`/`RapidsShuffleClient` move them over `RapidsShuffleTransport`.
- MULTITHREADED: writer thread pool serializes and compresses on the CPU into memory-first partial files that spill to disk (`docs/design/rapids_shuffle_manager_v2_phase1_design.md`, `..._phase2_design.md`).
- GPU/host/disk movement for other plugin data goes through `spill/SpillFramework.scala`.

Spark shuffle manager API, from apache/spark PR 60903 (branch `winningsix/spark@SPARK-62376`, `core/.../shuffle/ShuffleManager.scala`, `shuffle/streaming/*`):

- Two manager kinds. `BlockingShuffleManager`: output is materialized as blocks served through a `ShuffleBlockResolver` (the ESS-compatible path). `PipelinedShuffleManager`: the reader starts while the writer runs; output is served out-of-band; no resolver.
- Routing is per dependency: `spark.shuffle.manager` for ordinary shuffles, `spark.shuffle.manager.incremental` for `PipelinedShuffleDependency`.
- Pipelined writer (`StreamingShuffleWriter`): per-partition network buffers flushed at 90% full or after a max wait; memory bounded by a semaphore (backpressure), no spill; `write()` returns only after every reader sends a termination ack carrying the last sequence number, which the writer validates; optional per-message checksum. `MapStatus` is a zero-length placeholder.
- Pipelined failure: all stages of the group are admitted together; any executor loss or fetch failure in the group aborts the group (`PipelinedGroupLostException`). A batch query reruns once with ordinary shuffle. No stage-level retry inside the group.
- The pipelined path applies no compression or encryption.

## Architecture

Both Spark shuffle manager interfaces, `BlockingShuffleManager` and `PipelinedShuffleManager`, hook into this architecture. Each is an adapter: it passes blocks and the shuffle kind to intake on the write side and receives batches from transfer on the read side. Everything below the adapters is shared.

```mermaid
flowchart TB
  subgraph EX["Spark Shuffle Manager (Blocking or Pipelined)"]
    subgraph TASK["GPU task"]
      G["GPU batch"] --> GC["Optional GPU compression"]
      GC --> SUB["submit(block, hint, shuffle kind)"]
    end
  end

  subgraph SVC["RESS"]
    subgraph MG["1. Manager"]
      direction LR
      IN["Intake<br/>backpressure"] ~~~ META["Block catalog"] ~~~ POL["Tier placement policy"]
      PR["Processor (optional)<br/>compression, encryption"] ~~~ ROUTE["Transport routing"]
    end
    subgraph ST["2. Tiered store: any tier holds and serves"]
      direction LR
      T_G["GPU"] <--> T_H["Host"] <--> T_D["Disk"]
    end
    TR["3. Transfer: Fetch, Push, RTM<br/>sequence numbers, checksums, flush bound"]
    subgraph TP["4. Transport"]
      direction LR
      UCX["UCX"] ~~~ NET["Netty"] ~~~ OTH["Others"]
    end
    MG <--> ST
    ST --> TR
    TR --> TP
  end

  subgraph PEER["Peer RESS"]
    CHK["Verify sequence and checksum"] --> REV["Reverse recorded transforms"] --> OUT["GPU batch for reducer"]
  end

  SUB --> MG
  MG -.->|backpressure| SUB
  TP --> PEER
  PEER -.->|completion ack| TP

  RATES(["5. Published stage rates"])
  SVC -.-o RATES
```

Reading the diagram:

- The manager has five parts. Intake accepts blocks and applies backpressure. The block catalog holds metadata for every block and is updated when the store moves a block. The tier placement policy decides the tier for each block and when to move it, from the hint, shuffle kind, pool state and stage rates. The processor runs on a move when the policy asks for it. Transport routing picks the transport per shuffle kind.
- Transfer looks up block locations in the catalog, then reads from the store.
- Intake places a block directly in any tier. A block does not have to pass through GPU memory or host memory first.
- Any tier serves blocks. Transfer reads from whichever tier holds the block when it is requested.
- Moves between tiers happen either as-is or through the processor. Which one is chosen per block, from the hint and job conditions (pool occupancy, measured stage rates, consumer readiness).
- Every transform is optional. A block can be served raw from any tier, and the receiver reverses only what the transform record lists.

Per-block transform record, appended in this order on the write path and reversed on read:

| Position | Entry | Added by |
|---|---|---|
| 1 | gpuCodec (optional) | Executor task thread |
| 2 | cpuCodec (optional) | Processor |
| 3 | encryption (optional) | Processor |

Mode composition:

| Mode | Spark manager kind | Intake hint | Tiers typically used | Transfer pattern | Transport | Failure handling |
|---|---|---|---|---|---|---|
| Standalone | Blocking | Default | GPU, host, disk | Fetch | Netty | Fetch failure, stage retry |
| External shuffle | Blocking | Disk | host, disk | Fetch | Netty | Fetch failure, stage retry |
| UCX/GPU-cached | Blocking | GpuCache | GPU, host | Fetch | UCX | Fetch failure, stage retry |
| RTM | Pipelined | Realtime | GPU, host | RTM | Netty or UCX | Group loss, no partial result |

Compression and encryption are decided per block from the hint and job conditions. A shuffle can disable them entirely; RTM may run with both off. The tiers column is the default preference, not a limit: skew can move blocks to any tier.

## Goals / Non-Goals

**Goals:**
- Agreement on the five components, their boundaries, and the mode mapping.
- One write-side interface and one transfer component shared by all modes.

**Non-Goals:**
- Implementation plan, code layout, or migration of existing modes. These follow as separate changes once the architecture is agreed.
- Compression policy (which codec, where, when). The architecture only fixes where the choice is recorded.
- Configuration surface.

## Decisions

1. **The architecture sits below Spark's manager choice.** A `BlockingShuffleManager` and a `PipelinedShuffleManager` are thin adapters over the same components. The adapter passes the shuffle kind with each hand-off; the kind selects failure semantics, completion protocol and latency behavior. Alternative: one manager that picks RTM per block from a hint; rejected because Spark decides pipelining per dependency at planning time and co-schedules the group.
2. **A manager layer coordinates RESS.** It contains intake (with backpressure), the block catalog (shuffle and map, partition, current tier, size, transform record), the tier placement policy (tier and move decisions from hint, shuffle kind, pool state and stage rates), the processor, and transport routing. The store and transfer act on its decisions and report tier changes and lookups through the catalog. Alternative: each component keeps its own metadata and the transfer picks a transport from configuration; rejected because placement, movement and routing decisions need one view of every block.
3. **Components are swappable behind interfaces.** Manager, tiered store, processor, transfer, transport and rate sink each have an interface; an implementation can be replaced without changing the others. A no-op processor is a valid implementation.
4. **Hints are advisory and reported.** The store honors a hint within pool limits and records when it could not. Alternative: hard constraints that fail the task; rejected because skew must not fail tasks.
5. **Every block carries a transform record.** The receiver reverses it in reverse order. Alternative: receiver infers transforms from configuration; rejected because writer and reader configuration can differ and blocks within one fetch can differ.
6. **GPU compression runs in the task thread; CPU compression and encryption run in the processor; all are optional per block and can be disabled per shuffle.** Whether a block is compressed is decided from its hint and job conditions. Alternative: compression fixed per mode by configuration; rejected because the right choice changes with skew, pool occupancy and measured throughput.
7. **Every tier is servable.** Transfer reads from GPU, host or disk without first moving the block. Alternative: serve only from one tier per mode; rejected because it forces moves that the reader does not need.
8. **Rates are bytes divided by busy time per stage**, excluding time waiting on input. Publication failures never fail shuffle.
9. **Fetch, push and RTM are patterns of one transfer component over a transport interface.** Alternative: a separate client/server per mode, as today; rejected because it duplicates reversal, flow control and failure reporting.
10. **Integrity is part of transfer, for every pattern.** Each message carries a per-(writer, partition) sequence number and an optional checksum. For pipelined shuffles the sender's map task does not complete until every receiver confirms the last sequence number, matching Spark's termination-ack contract. For blocking shuffles the checksum is verified on fetch.
11. **Failure semantics follow the manager kind.** Blocking: a transfer failure is a fetch failure; Spark retries the stage and stored blocks remain servable. Pipelined: any transfer or integrity failure in the group is reported as group loss to the pipelined adapter; no partially received data is delivered to the consumer; the shuffle's state on every peer is released.
12. **Latency is bounded for pipelined shuffles.** Data held for a pipelined shuffle is sent no later than a configured maximum wait after it was produced, even when the send unit is not full. Blocking shuffles have no such bound.

## Risks / Trade-offs

- [Extra hand-offs between components cost throughput] → measure per mode against the current stacks before replacing either.
- [Hint semantics drift between modes] → one hint set and one conformance test across modes.
- [Transform record changes the wire format] → version the frame.
- [Pipelined writer parks while holding the GPU semaphore (backpressure, termination-ack wait); readers on the same executor cannot get the GPU] → release the GPU semaphore before any wait in the pipelined path; test with reader and writer tasks on one executor. Inferred from the Spark writer's wait loops; not reproduced.
- [Pipelined groups need all stages' tasks admitted at once on GPU executors] → state the slot requirement per group; out of scope for the shuffle components, owned by the scheduler.
- [Block granularity is coarser than Spark's network buffers, which raises RTM latency] → the flush bound applies to the send unit, not to the GPU block; the transfer may split blocks.

## Open Questions

- For pipelined shuffles, may the store spill to disk under skew, or must it apply backpressure as Spark's writer does.
- Whether CPU encryption of block bytes is required in addition to transport-level encryption.
- Which component consumes live rates during a query.
