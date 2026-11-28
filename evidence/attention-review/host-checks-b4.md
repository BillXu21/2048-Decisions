# B4 — device-side finite check is exact but does not clear the speed gate

Keep the reference finite checks. Replacing full host reads for the target and final PPO boundary finite checks with two device reductions returning one scalar each matched every exactness check but did not give a reproducible end-to-end improvement under the prespecified timing-range screen.

| Warm or cold metric | Reference | Device scalar checks |
|---|---:|---:|
| Warm PPO chunk, median [range] | 12.774 s [12.711, 12.788] | 12.684 s [12.675, 12.716] |
| PPO throughput | 320.7 transitions/s | 322.9 transitions/s (+0.7% median) |
| Warm BC minibatch, median [range] | .1670 s [.1653, .2255] | .1654 s [.1651, .1687] |
| Total lowering + compilation, median | 13.43 s | 14.18 s |
| Process allocator peak | 1,633.1 MiB | 1,633.1 MiB |

BC was unchanged by design and its timing ranges overlapped. The candidate passed actor-gradient, BC state/metrics, complete PPO next-state/trace and injected float64 KL-stop parity. Three AB/BA/AB rounds used six fresh CUDA processes and the same Adam-16 and expert BC fixtures. No other optimization was enabled. Full-commit checkpoint reads and pinned safety checks were not removed.

Run `overnight-20261128-213916` completed in **537.50 s**, loaded **1,800 MHz**, peak **70°C / 2,237 MiB**, maximum telemetry gap **1.21 s**. Worker/owner, reset and post-reset query returned 0. Result seal `c53fe3654c2fcc592e4f292b4e04f2d3e6e0427fb1b346228aaadcc66be8bfad` and all six legs verified. No committed updates or final seeds.

**Disposition:** do not add this to the [accepted combination](combined-efficiency-b1-b2.md). Lazy epoch uploads passed CPU parity but move the same permutation bytes and add a device-slice operation per minibatch; the reference trace showed little dedicated copy time. No CUDA claim for that path. Fusion, BC index refactoring, and donation were investigated at the level of the actual trace and update dependencies, not benchmarked: device work filled 95% of the captured span, copy tracks summed to about 2.39 ms, and no bottleneck or liveness result justifies the added parity risk. Reopen only with evidence of launch gaps, CPU/BC indexing bottlenecks, or an actual memory limit on an otherwise worthwhile workload.
