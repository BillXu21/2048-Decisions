# TPU.4 — single-chip attention audit, partial

**2026-12-05:** The trained inputs and local fixtures are verified, but no hardware benchmark completed. The first Colab v5e-1 assignment reached `READY`; the worker put host XLA dump flags into the libtpu argument parser, which rejected them before any benchmark. The sealed failure log was exported and that runtime was released. The launcher was corrected to send those flags only through `XLA_FLAGS`. Its next invocation encountered a different, unnamed v5e-1 assignment and exited without touching it or requesting another TPU.

| Actor | Actual BC exposures | Parameters | Width / heads / head dimension / blocks | Attention input for `B` boards |
|---|---:|---:|---|---|
| KBC.4 original | 21,999,872 | 1,038,849 | 160 / 5 / 32 / 3 | `[32B,16,160]` |
| KBC.6 original | 36,998,656 | 1,038,849 | 160 / 5 / 32 / 3 | `[32B,16,160]` |
| KBC.6 larger | 5,002,240 | 3,180,481 | 224 / 7 / 32 / 5 | `[32B,16,224]` |
| KBC.7 joint | 12,660,992 | 1,080,193 | 128 / 2 / 64 / 5 | `[4B,128,128]` |
| KBC.7 wide independent D4 | 5,513,472 | 3,336,577 | 256 / 4 / 64 / 4 | `[32B,16,256]` |

- Read the configs and parameter shapes from the actual sealed endpoints; validated checkpoint digests and KBC.6/7 producer receipts. Local BF16 lowering checked that D4 is expanded only once, including in the joint variant. Actual CPU fixtures checked finite original and joint actor gradients and one Adam step with a masked tail. They do not qualify TPU performance or numerical recovery.
- The original already uses fused QKV. Its logical attention products cost 5.24M forward FLOPs per layer per decision versus 314.57M for QKV/output and FF projections. That is only a nominal arithmetic count: it gives no peak-memory padding, achieved arithmetic efficiency, or measured-time ranking. The KBC.7 joint model mixes orientations and cannot stand in for a block-diagonal independent-scoring variant.
- **Unavailable:** XProf/physical padding, MXU utilization, HBM and on-chip traffic, architecture/geometry throughput, TPU exact recovery and targeted candidate improvements. Keep the [TPU.3 eight-chip reference](tpu-3.md) unchanged. First run the repaired single-chip reference and profiling gate on a dedicated assignment; do not recommend a packed variant from static token length or inferred padding.

See the [KBC.6–7 checkpoint provenance](../kbc6-kbc7-attention-bc.md). No production training, actor promotion, checkpoint writes, or Kaggle run was performed.

**Allocation follow-up (2026-12-05):** After the unnamed runtime was disconnected, the corrected v5e-1 allocation timed out before assignment. The v6e-1 fallback was rejected by the backend. Both post-attempt listings confirmed no active assignments. Neither attempt uploaded inputs or started the worker; the hardware findings remain unavailable.

**Successful v5e-1-only retry:** See the [measured hardware audit](tpu-4-v5e.md) for single-device recovery, padding, operation attribution, three qualified architecture cells, and effective-batch results.
