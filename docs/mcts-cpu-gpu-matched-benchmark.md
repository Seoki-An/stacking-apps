# CPU/GPU fixed-batch comparison

Updated on 2026-11-18 after reading the new `../stacking-paper/root.pdf`,
“Planning Irregular Stone Stacking via GPU-Accelerated Monte Carlo Tree Search
with Differentiable Pose Optimization.” Preparation ran no timing experiments.
All 144 requested fixed-batch trials subsequently completed on 2026-11-19; see
[measured results, outcome checks and figures](mcts-cpu-gpu-fixed-batches-results-20261118.md).

The main comparison is now **time to process the same N batches, each containing
the same B candidate inputs**, rather than MCTS searches with equal iteration
limits. Equal MCTS iterations do not guarantee equal batches, candidates,
failures or solver work. Whole-search node throughput remains an auxiliary test.

## Current code and paper alignment

The current working tree, including existing uncommitted changes, is used and
pinned by content hashes. Relevant changes since the previous preparation are:

- Root candidates are evaluated once in the full scene (`8db10f1`). The current
  evaluator has a `full_scene` keyword; the old timing wrapper did not forward
  it and would fail. The wrapper now forwards it and records root/full-scene
  batches separately from ordinary descendant evaluations.
- Targeted generation combines retries into one native request (`c6b382a`).
  Shared score maps, contact arrays and native scoring reduce host work.
  Native CUDA changes also let converged jobs advance while slower solves
  continue. Historical batch timing measurements do not describe these kernels.
- The current dirty working tree removes excavator's pre-simulation target-XY
  filter and changes empty-pool root retries. These changes are preserved.
- Named inventories now exist. Both comparisons explicitly select `real`
  (49 stones) and target `default`: 2.0 × 6.0 × 2.5 m, 5-degree taper.
- Section IV-C of the paper describes whole-structure dynamics at every depth.
  Current platform YAML uses a 3 m distance-freezing approximation for deeper
  evaluations; root evaluation overrides it. For this paper comparison,
  **both backends disable distance freezing at every depth** through a local
  benchmark override. Platform YAML is unchanged. All eight horizontal force
  trials and full-scene disturbance mobility remain configured identically.

The manifest records the paper PDF hash, resolved target, physical profiles,
native binding and Python wrapper hashes, application sources, configurations,
assets and exported inputs. It identifies the actual working tree and binary,
not just a commit label. Changes to runtime inputs require new preparation.

## Why one common batch size of 32 is insufficient

32 may leave insufficient independent work to amortize CUDA launch, transfer
and host-side costs. The previous preparation also forced GPU posegen and
placement chunks down to B and reduced its simulation capacity. That is an
additional restriction beyond sharing a logical MCTS batch size.

The current CUDA profile has a 256-candidate CEM population, 64 retained roots,
generation cap 64, evaluation cap 128 and posegen capacity 1,024. CPU currently
uses CEM population 96, 32 roots, generation cap 32 and evaluation cap 12.
Comparing those whole profiles directly would mix backend performance with
different search workloads.

Prepare **B = 32, 64, 128, 256**, with **N = 10 timed batches** at each size.
Keep native CUDA limits at their current values: posegen 1,024, placement chunks
128, and simulation capacity 512. A simulation job can be one disturbance trial;
it is not an MCTS node. Realized internal chunks can therefore differ from B.
Larger B is not assumed to be faster; it can increase latency, memory use and
feedback delay. Current performance must be measured before selecting a size.

The older [CUDA batch sweep](excavator-cuda-batch-sweep.md) found a benefit from
128 over 32 on its then-current workloads. Those results motivate the sweep;
they are not measurements of today's code or a guarantee of GPU acceleration.

## Primary experiment: fixed candidate replay

`benchmarks/benchmark_excavator_fixed_batches.py` exports recorded root candidates
without solving or simulating anything. At the current source
`.stacks/test2.stack`, the workload windows are:

| Case | Recorded placement steps | Stones already placed |
| --- | --- | --- |
| early | 1–5 | 0–4 |
| middle | 11–15 | 10–14 |
| late | 21–25 | 20–24 |

Windows supply enough distinct requests for B=256 without duplicating a request
within a batch. They are mixed recorded scenes, not one repeated checkpoint.
Repeated records are deduplicated by source step, object and initial/action
poses; both accepted and failed recorded candidates remain in the bank. These
are candidates retained by the historical run, not a new unbiased proposal set.
Preparation verifies target, catalog order, densities and OBJ/PLY hashes.

For seeds 0, 1, 2, one frozen permutation defines both devices' candidate order.
It cycles only between batches as necessary; the bank is at least B large.
Seeds change replay order, not optimizer noise or the physical force directions.
The manifest stores a hash of every ordered batch plan.

The two stages are evaluated **independently**:

1. **Pose optimization:** the same parent state, object ID and recorded initial
   pose enter each native optimizer. CPU queues B requests across 12 owned
   solver workers; GPU submits the batch to its native solver. Every request
   counts, including invalid or nonconverged solves. Recorded support-height
   metadata is unavailable and set to zero; the current native adapter uses
   only the recorded pose, not this metadata.
2. **Physical evaluation:** both devices receive the same recorded action
   poses. GPU optimizer outputs are not fed into simulation, so backend pose
   differences cannot change the simulation inputs. Timing includes settling,
   whole-structure simulation, configured force trials, reward/geometry work
   and transition-result construction. CPU uses 12 evaluator workers; GPU uses
   2 CPU result workers. Sampling, pose optimization, selection and backup are
   excluded from this stage.

Each trial runs in a fresh process. After setup, one identical-size batch warms
each backend; then exactly N batches are timed. Primary time is the sum of the
synchronous stage-call durations. Input indexing/copying, warmup, diagnostic
aggregation and file output are outside these intervals. Native calls return
completed results, so CUDA submission time alone is not being measured.
BLAS/OpenMP/MKL each use one thread to avoid CPU worker oversubscription.

The primary table for each stage/case has the following structure; completed
values are in the [results report](mcts-cpu-gpu-fixed-batches-results-20261118.md):

| B | Timed batches N | Candidates N×B | CPU total seconds | GPU total seconds | CPU/GPU time ratio |
| --- | --- | --- | --- | --- | --- |
| 32, 64, 128, 256 | 10 | 320, 640, 1,280, 2,560 | see results | see results | see results |

Mean and sample standard deviation of total times across seeds are reported,
along with seconds/batch, candidates/s and outcomes. The ratio is mean CPU
time / mean GPU time for the **same B, N, case and stage**. Across different B,
N×B changes: raw total seconds are not an equal-work comparison across the sweep.

Numerical convergence, rejection, settling and early termination can still
differ between CPU and GPU. Same inputs/batches do not mean identical native
iterations or simulation timesteps. Failure/convergence counts and actual
disturbance-trial counts must accompany time results. A failed candidate does
not stop the batch sequence or reduce N. A backend error aborts the trial;
incomplete results cannot enter the summary.

Neither stage time nor their sum is an end-to-end MCTS speedup. The simulation
stage uses frozen recorded poses independently of the optimizer. Search quality,
successful sequence length and target filling require separate experiments.

## Preparation only

From the repository root with the project Python:

```bash
python benchmarks/benchmark_excavator_fixed_batches.py prepare \
  --source .stacks/test2.stack \
  --output .stacks/benchmarks/cpu-gpu-fixed-batches-20261118 \
  --batch-sizes 32 64 128 256 --batches 10 --seeds 0 1 2
```

Preparation writes:

- `protocol.json`: exact work, input plans, physical scope and pinned inputs;
- `early.pkl`, `middle.pkl`, `late.pkl`: trusted local recorded candidate banks;
- `runs/`: initially empty; 144 fixed-stage timing trials are planned;
- `mcts/`: a separately prepared, optional whole-search comparison, with 72
  planned trials on the empty, 10-stone and 20-stone scenes.

Preparation does not construct inventories, start native solvers, allocate CUDA
workspaces or run searches/simulations. Recorded scenes are not revalidated by
preparation. Output directories must be new; existing artifacts are preserved.
Run `prepare` in a new directory for protocols created before the scripts moved
to `benchmarks/`. Prepared protocols pin absolute script paths and hashes.

## Execute later, when requested

Only the explicit `run` subcommand performs measurements:

```bash
python benchmarks/benchmark_excavator_fixed_batches.py run \
  --output .stacks/benchmarks/cpu-gpu-fixed-batches-20261118
```

It runs sequentially with backend order alternating by seed and stage. It
imposes no wall-clock time budget and does not overwrite logs/results. Use the
recorded interpreter, GPU access and an otherwise idle machine. A failed suite
requires preparation in a new directory. Only fixed-stage replay runs here;
the auxiliary MCTS experiment does not start automatically.

`summary.json` verifies identical batch count, candidate count, ordered input
plan, corpus, native binary, inventory and physical profiles for paired trials.
It can be regenerated without computation using the `summarize` subcommand.

## Auxiliary whole-search throughput

The prepared `mcts/` comparison uses the **same CUDA-derived search policy on
both backends**: CEM 256/64, root cap 64, generation cap 64, maximum depth 6.
Only the evaluation batch cap is swept through 32/64/128/256; native CUDA
capacities remain unrestricted by B. Each search requests 4,096 iterations with
`max_search_time: null`. Finite-tree/proposal exhaustion can end it sooner.

The metric remains new tree children / search seconds, including physical
failures and generation/retry overhead. Proposals rejected before node creation
and repeated evaluation of an existing node do not count as new nodes. Actual
generation requests, full-scene/root batches, ordinary evaluation batches,
failures and selected placements are saved.

Even with a common evaluation cap, current root admission uses
`min(evaluation_batch_size, evaluator.worker_count)`. CPU roots may therefore
be evaluated in groups of 12 while GPU roots use larger groups. Descendant
availability and progressive widening can also leave batches partially full.
Thus equal caps/iterations are not equal actual batch work; this motivates the
fixed replay as the primary timing comparison.

To execute this optional experiment separately:

```bash
python benchmarks/benchmark_excavator_mcts_matched.py run \
  --output .stacks/benchmarks/cpu-gpu-fixed-batches-20261118/mcts
```

No sensing, robot execution, grasp or motion planning is included in either test.
