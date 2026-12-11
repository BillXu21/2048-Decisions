# TPU.17 — Physical TPU ownership repair

## Root cause

[Kaggle notebook version 1](https://www.kaggle.com/code/billll/2048-tpu17-adaptive-native-ppo) mounted and verified the dataset payload, completed physical v5e-8 reference admission, and matched **197/197** leaves from Adam **144** in the unchanged TPU.16-style replay. The adaptive process then acquired all eight devices, passed raw numerical parity, and sealed its nonzero-Adam raw admission state. Its replay subprocess failed to initialize TPU at `open(/dev/vfio/1): 16: Device or resource busy`. The adaptive parent, which had just computed the next-state reference on TPU, was still waiting inside `subprocess.run`. Terminal state at **251.66 s**: one write, zero campaign chunks or transitions. The optimizer-origin gate used the same overlapping pattern but was never reached. This was an accelerator ownership error, not a failed numerical comparison, dataset mount failure, or storage exhaustion.

Local records: `jax_experiments/tpu_qualification/tpu17-repair-v5/kaggle-attempt-1/{runtime.log,failure-evidence/tpu17/terminal.json,failure-evidence/tpu17/physical-reference/replay.json}`.

## Repair and scope

- The CPU-only launcher reuses TPU.16's sequential process-group watchdog and wait/reap for the physical anchor and replay, then for adaptive prepare, raw replay, screening, optimizer replay, and continuation. It imports no JAX and forces its own backend selection to CPU; its worker environment still explicitly selects TPU in production.
- The adaptive worker no longer spawns a replay subprocess. At both handoffs it drains its writer and leaves a sealed origin plus expected next-state hashes. The fresh worker must reproduce **all 198 leaves** from nonzero Adam. The resumed campaign reopens the existing recovery index and reloads full states, not reconstructed optimizer moments. The optimizer handoff carries forward healthy candidates, prior panel results, ranking, best scores, counters, and the original deadline.
- If the initial replay child fails, one serial re-verification is allowed and only the exactly verified raw origin can be extended. If the optimizer replay fails, its branches remain ineligible and a fresh worker resumes the previously replayed raw origin. An origin that cannot be replayed is never silently accepted. Persistent storage failure remains fail-closed.
- The production configuration, pinned training inputs, and all other 83 payloads match the previously smoke-tested v5 ZIP. Changed payloads: `tpu17_launch.py`, `tpu17_campaign.py`, `async_checkpoint.py`. Async disk writes occur inside the current owner; the writer is joined and retained files are checked before handoff. Critic fitting and evaluation run in the owner, not as accelerator subprocesses. The unchanged environment setup uses package metadata and venv/pip, followed by the existing physical workers; none of the supervisor's imports initialize JAX.

## Local sealed packet

| Artifact | SHA-256 |
|---|---|
| `tpu17-stage-owner-v1/tpu17-input.zip` | `6abc303c8cf201ebe9dda2c7d4716490c1001a9784bc06246f930acfede548ad` |
| Exact source-embedded notebook, local validation only | `32fc8152503f3abe00aeb0152640338ead4600146f842e38fcfb15d061dfbbe3` |
| `tpu17-transport-owner-v1/notebook-pending-dataset/tpu17.ipynb` (3,326 bytes) | `d4f5ae30c3c555e02ba21c868d5d3f7aa8d4bdb4da53eb466868d457b7b104e4` |
| Pending metadata template (not upload-ready) | `69e96a7ea6db429e99ab55f2e84cf5477b6c609cf1bc474bb9f29383dfb2b5bc` |

The opaque dataset file carries the exact source ZIP bytes. The compact production bootstrap cannot accept the old private dataset version because the embedded expected digest has changed. `tpu17_transport.py` finalizes upload metadata only when provided an explicit version and a downloaded file with the new pinned digest. No dataset was updated and no notebook was submitted for this repair. Physical qualification remains outstanding.

## WSL lifecycle and fault validation — passed

- An Ubuntu WSL fixture took a nonblocking exclusive lock **before importing JAX** in each real worker and rejected startup if any previous owner PID was still alive. A negative control holding the lock returned `BlockingIOError`; it did not enter the worker. The supervisor never imported JAX. This reproduces exclusive ownership but does not emulate `libtpu` or VFIO itself.
- The exact sealed notebook completed the five-owner sequence: prepare → raw replay → screen → optimizer replay → continuation. Raw and optimizer replay reproduced **198/198** leaves from Adam **16** and **48** respectively. The continuation resumed all three admitted optimizer branches at Adam 48 from the same sealed winner, then exercised extension, raw fallback and orderly shutdown. **16 real chunks / 16,384 transitions** and **91 rehashed artifacts**, including **31 checkpoints**. Elapsed **1,046.53 s**, output **477,442,878 bytes**, handoff drains **0.53 s** and **7.49 s**, final drain **12.48 s**. The smoke's preexisting interrupted-copy injection caused synchronous fallback; physical asynchronous performance is not inferred.
- A separate run deliberately failed the first raw replay child **after lock acquisition**. The supervisor reaped it, started a new exclusive owner that verified all 198 leaves, and launched a raw-only continuation with no experimental arms admitted. It trained **one actual chunk (1,024 transitions)** and sealed the selected state at the simulated deadline. The fault was injected at the raw replay gate; optimizer replay was tested on its success path, not with the same fault.
- The compact bootstrap was separately checked against the same sealed ZIP: valid payloads extracted and handed off to the production entrypoint; corrupt bytes were rejected before extraction. The independent full-smoke verifier also checked the production configuration was unchanged and isolated from local settings.

Local validation receipts: `jax_experiments/tpu_qualification/tpu17-owner-smoke-v1/{owner-trace.jsonl,verified-summary.json,working/events.jsonl}` and `jax_experiments/tpu_qualification/tpu17-owner-fault-v1/{owner-trace.jsonl,working/progress.json,working/terminal.json}`. The repaired bundle is locally qualified; it has not been run on physical TPU and needs a new private dataset pin before any authorized launch.
