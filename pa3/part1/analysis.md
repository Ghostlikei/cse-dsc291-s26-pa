# Part 1.3 — Benchmark Analysis

Setup: I ran `mpirun -n 4 python part1/benchmark.py` on the local PA3
environment using MPICH 4.1.2 through `mpi4py`. The implementation uses NumPy
float64 arrays, four MPI ranks, four experts, and `topk=2`.

| batch | feature dim | hidden dim | output dim | SimpleMoE (ms) | MoE_TP (ms) | MoE_EP (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 32 | 64  | 256 | 64  | 0.83 | 1.42 | 1.72 |
| 64 | 64  | 256 | 64  | 1.64 | 2.83 | 3.06 |
| 32 | 128 | 512 | 128 | 2.57 | 1.77 | 2.79 |

At the small and medium batch sizes, the serial reference is fastest because
the expert MLPs are small and the Python/MPI collective overhead dominates.
Tensor parallelism pays an `Allgather` in each sharded linear layer, while
expert parallelism pays two pickle-based `alltoall` exchanges per forward pass
to route tokens to experts and return their outputs.

As the hidden dimension grows, TP becomes faster than the serial baseline
because the larger matrix multiplications provide enough compute to amortize
the column-shard gathers. In this regime TP is moving toward compute-bound
behavior. EP remains mostly communication-bound in this implementation: each
rank sends variable-sized token buckets, does a small local expert batch, and
then sends results back. EP should improve for larger batches or more expensive
experts, but at these sizes routing traffic and Python object serialization are
the main bottlenecks.
