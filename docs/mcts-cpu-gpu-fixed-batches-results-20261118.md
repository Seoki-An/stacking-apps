# CPU/GPU fixed-batch timing results

Completed: 2026-11-19T04:56:53.585139+09:00.

All 144 planned trials completed. Each trial times exactly 10 batches after one untimed warmup batch. Each CPU/GPU pair uses the same candidate inputs, order, batch size, native binary and physical profiles. Values below are mean ± sample standard deviation over seeds 0, 1 and 2 (different frozen replay orders).

Hardware: AMD Ryzen 9 9900X (12 CPU workers), RTX 5060 Ti 16 GiB (2 CPU result workers), driver 580.178.04. Target: default; real 49-stone catalog. Full-scene dynamics; eight configured force probes. No wall-clock deadline was imposed.

Pose optimization and physical evaluation are independent replays. Physics receives the same recorded action poses on both devices, rather than the corresponding optimizer outputs. These times and their sum are not an end-to-end MCTS speedup.

![CPU/GPU batch processing times](benchmarks/excavator-cpu-gpu-fixed-batches-20261118.svg)

## Findings

Physical evaluation is 15.58–34.45× faster on GPU over the tested workloads. At B=256, CPU/GPU ratios are 29.94× (early), 34.32× (middle) and 21.51× (late).

Pose optimization favors CPU in all early cases. GPU becomes faster at B≥128 in middle scenes and B≥64 in late scenes; at B=256 its time ratios are 1.50× and 1.98× respectively. B=32 alone therefore understates the available GPU throughput in these workloads.

All posegen outputs have the native valid flag, but the converged flag is set for 58.58%/38.01% (early CPU/GPU), 76.96%/42.12% (middle), and 83.51%/33.33% (late). These are timing measurements with the same inputs and configured tolerances; they do not establish equivalent optimization quality. Inspect final pose/contact quality before using the optimizer timing ratio as a quality-matched claim.

Physical failure totals match in every paired condition. Disturbance-trial counts match in early/middle scenes; GPU executes 0.42–0.46% more in late scenes (listed below). Matching failure totals alone does not establish matching per-candidate decisions or trajectories.

## Pose optimization

| Scene | B | CPU time, 10 batches (s) | GPU time, 10 batches (s) | CPU/GPU time |
| --- | ---: | ---: | ---: | ---: |
| early | 32 | 0.379 ± 0.006 | 1.423 ± 0.026 | 0.27× |
| early | 64 | 0.658 ± 0.003 | 1.621 ± 0.016 | 0.41× |
| early | 128 | 1.187 ± 0.015 | 2.270 ± 0.018 | 0.52× |
| early | 256 | 2.257 ± 0.009 | 3.327 ± 0.014 | 0.68× |
| middle | 32 | 1.352 ± 0.035 | 2.093 ± 0.016 | 0.65× |
| middle | 64 | 2.395 ± 0.048 | 2.502 ± 0.010 | 0.96× |
| middle | 128 | 4.308 ± 0.087 | 3.656 ± 0.002 | 1.18× |
| middle | 256 | 8.128 ± 0.045 | 5.408 ± 0.023 | 1.50× |
| late | 32 | 2.717 ± 0.073 | 3.020 ± 0.024 | 0.90× |
| late | 64 | 4.931 ± 0.021 | 3.927 ± 0.019 | 1.26× |
| late | 128 | 9.024 ± 0.065 | 5.732 ± 0.023 | 1.57× |
| late | 256 | 17.454 ± 0.185 | 8.826 ± 0.014 | 1.98× |

## Physical evaluation

| Scene | B | CPU time, 10 batches (s) | GPU time, 10 batches (s) | CPU/GPU time |
| --- | ---: | ---: | ---: | ---: |
| early | 32 | 49.347 ± 0.311 | 3.167 ± 0.019 | 15.58× |
| early | 64 | 99.423 ± 0.222 | 4.109 ± 0.019 | 24.20× |
| early | 128 | 199.966 ± 0.929 | 6.825 ± 0.065 | 29.30× |
| early | 256 | 403.524 ± 1.177 | 13.476 ± 0.053 | 29.94× |
| middle | 32 | 212.796 ± 0.944 | 8.734 ± 0.042 | 24.36× |
| middle | 64 | 429.087 ± 1.007 | 13.815 ± 0.071 | 31.06× |
| middle | 128 | 848.114 ± 6.803 | 24.618 ± 0.139 | 34.45× |
| middle | 256 | 1691.738 ± 1.525 | 49.289 ± 0.218 | 34.32× |
| late | 32 | 347.824 ± 1.972 | 19.372 ± 0.204 | 17.95× |
| late | 64 | 663.919 ± 6.603 | 30.903 ± 0.137 | 21.48× |
| late | 128 | 1255.505 ± 12.877 | 56.660 ± 0.221 | 22.16× |
| late | 256 | 2430.321 ± 24.206 | 112.974 ± 0.227 | 21.51× |

## Numerical outcomes and scope

Same input counts do not guarantee identical solver iterations or simulated timesteps. The raw results include native convergence, failure reasons and actual disturbance-trial counts. Report timing together with those outcomes, particularly where optimizer convergence differs.

| Scene | B | CPU/GPU posegen valid | CPU/GPU posegen converged | CPU/GPU physical failures | CPU/GPU disturbance trials |
| --- | ---: | ---: | ---: | ---: | ---: |
| early | 32 | 960/960 | 563/365 | 3/3 | 7680/7680 |
| early | 64 | 1920/1920 | 1124/729 | 6/6 | 15360/15360 |
| early | 128 | 3840/3840 | 2249/1459 | 12/12 | 30720/30720 |
| early | 256 | 7680/7680 | 4499/2920 | 24/24 | 61440/61440 |
| middle | 32 | 960/960 | 734/402 | 45/45 | 7600/7600 |
| middle | 64 | 1920/1920 | 1479/811 | 86/86 | 15208/15208 |
| middle | 128 | 3840/3840 | 2966/1624 | 174/174 | 30424/30424 |
| middle | 256 | 7680/7680 | 5903/3228 | 357/357 | 60832/60832 |
| late | 32 | 960/960 | 801/317 | 441/441 | 5272/5296 |
| late | 64 | 1920/1920 | 1602/641 | 893/893 | 10456/10504 |
| late | 128 | 3840/3840 | 3208/1279 | 1790/1790 | 20864/20952 |
| late | 256 | 7680/7680 | 6415/2563 | 3621/3621 | 41576/41760 |

Each outcome count sums the 3 replay orders (30 × B candidates). Different batch sizes process different total candidate counts, so compare CPU/GPU times at the same B. Across B, use candidates/s or seconds/candidate when assessing scaling.

The early/middle/late banks contain recorded roots from steps 1–5, 11–15 and 21–25. They span 0–4, 10–14 and 20–24 already placed stones. These are historical retained candidates, not an unbiased sample of all proposals. Inputs can recur across batches but do not repeat within a batch.

CPU worker evaluation includes the current Python/native stepping and result pipeline; GPU evaluation uses resident batched native simulation. The measurement is application-stage processing time, not an identical-work comparison of isolated kernels. The auxiliary whole-MCTS experiment was not executed.

Artifacts: [CSV](benchmarks/excavator-cpu-gpu-fixed-batches-20261118.csv), [protocol, hardware, validation and summary](benchmarks/excavator-cpu-gpu-fixed-batches-20261118.json), [timing figure PDF](benchmarks/excavator-cpu-gpu-fixed-batches-20261118.pdf), [SVG](benchmarks/excavator-cpu-gpu-fixed-batches-20261118.svg).

## Validation and reproduction

Independent post-run validation recomputed all 24 grouped summaries from 144 raw trial files, verified all 351 pinned input hashes, and checked 1,440 measured batches / 172,800 candidate slots plus 144 untimed warmup batches. Every trial log was empty (no reported errors). The preparation test suite passed 52 tests.

The exact local source/config/asset/corpus/native inputs are preserved in `runtime-inputs.zip` (351 pinned inputs plus protocol), with archive SHA-256 in `archive.json`. Raw per-batch results, complete provenance, the figure exporter, validation and environment versions remain under `.stacks/benchmarks/cpu-gpu-fixed-batches-20261118/`. The archive preserves the measured implementation; commit labels alone do not capture the existing uncommitted changes.

See [benchmark methodology and commands](mcts-cpu-gpu-matched-benchmark.md) for preparation and execution. The auxiliary whole-MCTS trials remain prepared and unexecuted.
