# M7 verification — OSWorld trajectory drift and speed

On 24 December 2026, persistent tape had the lowest measured inference and
wall time, but it missed Chrome light mode and ran all three tasks to the
35-step cap. Fair-5 finished Ubuntu cleanly and missed both Chrome tasks.
Only the archived vLLM run passed all three. These are single trials on a
selected subset of OSWorld.

| Backend | DND | Light | Etsy | Pass | Steps | Inference (s) | Wall (s) | Step P50 / P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Tokenophobia persistent | 1 | 0 | 1 | 2/3 | 105 | 90.48677 | 156.94 | 1401.56 / 1798.51 |
| Tokenophobia Fair-5 stateless | 1 | 0 | 0 | 1/3 | 88 | 276.59591 | 334.49 | 3786.92 / 4234.30 |
| vLLM 0.35.0 | 1 | 1 | 1 | 3/3 | 66 | 171.79766 | 212.27 | 3185.88 / 3648.25 |
| SGLang 1.0.1 | 0 | 0 | 1 | 1/3 | 85 | 232.02893 | 283.31 | 3266.33 / 3873.16 |

Scores are official `env.evaluate()` values for Ubuntu Do Not Disturb (DND),
Chrome light mode (Light) and Chrome password manager (Etsy). Persistent
used 47.3% less logged inference and 26.1% less task wall time than vLLM.
Fair-5 used 61.0% more inference. Its lower median decode time could not
offset recomputing vision and prefill for five frames. Persistent appended
892 prompt tokens per follow-up turn. Its prefill cost still increased
as the tape grew, from about 390 ms at step 2 to 610 ms at step 35.

The raw runs live outside the Git repository in `../bench/`. SHA-256 digests
identify the inputs to the tables.

| File | SHA-256 |
|---|---|
| `tokenophobia_persistent_results.json` | `4c2449bc3b76ef217680a613a8cdfa087b54717ede8236048751ca449f71b122` |
| `tokenophobia_stateless_results.json` | `a7e39f21bebab67615c297092cb6472e496f046cb22324e1dcbc543ab16aff5a` |
| `baseline_results.json` | `d260a833dfac952c7d5e70b5c7e2fb3bca2d8ea51ee9331fc79c776311e124f4` |

## Measurement

The host used an RTX 5060 Ti 16 GB (sm_120) and OpenSkydive-9B-Single256K-NVFP4.
OSWorld used the Ubuntu qcow2 with VirGL at 1920×1080. Docker ran unprivileged
with KVM and AMD renderD128 (vendor 0x1002), no GPU device requests and no
NVIDIA mapping. Inference ran on the host. Both runs used the same three
tasks in the same order, with a VM reset and engine reset per task.

* **Persistent** sends the system prompt once and appends a new frame and
  conversation delta to the committed tape. Frames go directly to BGRX.
* **Fair-5** rebuilds the system prompt and up to four prior frame/reply
  pairs plus the current frame each turn. The client encodes and decodes
  JPEG at quality 78 after drawing the cursor. Both modes use 1280×720
  input, 880 visual tokens per frame, greedy decoding, suffix burst,
  thought escape, a 128-token limit and at most 35 steps.
* **vLLM and SGLang** are archived runs from `../bench/baseline_results.json`.
  They used JPEG, five frames, a 256-token limit and 45 ms of post-action
  settling. Both new runs execute immediately after each reply, with six
  22 ms action slices and no settle sleep. The runner saved diagnostic
  screenshots on step 1, every fifth step and before evaluation.

The adapter originally preserved the final newline of the filled system
prompt. The checkpoint's `chat_template.jinja` trims it before `<|im_end|>`.
Before scoring, we corrected the adapter and mock expectation in the sibling
bench directory ([patch for the original harness](tests/m7_bench.patch)).
First-turn counts changed from 1923/1939/1923 to 1922/1938/1922, matching
vLLM. The objective and system template are unchanged.

Each total sums the corresponding logged step field in milliseconds and
divides by 1000. The JSON stores steps to 0.01 ms, so sums can differ slightly
from runner totals accumulated before rounding. Wall sums task `total_wall_s`
values (0.01 s precision), including input release and excluding model startup,
reset, client setup and evaluation. Step measures capture through execution,
including Python and IPC overhead. Capture includes VM screenshot acquisition
and client preprocessing, with the reset observation reused on the first step.
P50 is the median and P95 uses sorted index floor(0.95 × (n − 1)), as in the
runner. All pools individual steps across tasks.

Tokenophobia inference is the engine's CUDA-event vision + prefill + decode
time. It excludes frame I/O, engine capture/preprocessing and IPC. The archived
OpenAI-compatible timings span the streaming request, with prefill measured
to first token and decode from first token to stream completion. Vision is
included there but unavailable separately. Different timing boundaries,
histories, VM states and trajectory lengths limit direct speedup claims.

### Elapsed seconds

| Backend | Task | Pass | Steps | infer | prefill | decode | vision | capture | exec | step | wall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistent | DND | 1 | 35 | 29.46234 | 17.80280 | 6.12585 | 5.53372 | 20.60908 | 9.45873 | 59.64225 | 59.73 |
| Persistent | Light | 0 | 35 | 29.00103 | 17.80865 | 5.65320 | 5.53919 | 7.24589 | 10.39225 | 46.75298 | 46.82 |
| Persistent | Etsy | 1 | 35 | 32.02340 | 17.79573 | 8.69157 | 5.53608 | 8.11881 | 10.05190 | 50.31143 | 50.39 |
| Persistent | All | 2 | 105 | 90.48677 | 53.40718 | 20.47062 | 16.60899 | 35.97378 | 29.90288 | 156.70666 | 156.94 |
| Fair-5 | DND | 1 | 18 | 59.68001 | 36.79337 | 10.18363 | 12.70298 | 13.13578 | 4.82825 | 77.92912 | 78.00 |
| Fair-5 | Light | 0 | 35 | 109.67207 | 75.04821 | 8.39450 | 26.22937 | 7.39413 | 11.37552 | 129.01100 | 129.08 |
| Fair-5 | Etsy | 0 | 35 | 107.24383 | 74.93096 | 6.06830 | 26.24457 | 8.82939 | 10.66492 | 127.32408 | 127.41 |
| Fair-5 | All | 1 | 88 | 276.59591 | 186.77254 | 24.64643 | 65.17692 | 29.35930 | 26.86869 | 334.26420 | 334.49 |
| vLLM 0.35.0 | DND | 1 | 13 | 32.56327 | 22.87671 | 9.68660 | — | 7.75514 | 4.28742 | 44.60759 | 44.68 |
| vLLM 0.35.0 | Light | 1 | 18 | 46.69685 | 32.81923 | 13.87765 | — | 3.88011 | 5.65418 | 56.23346 | 56.30 |
| vLLM 0.35.0 | Etsy | 1 | 35 | 92.53754 | 66.14060 | 26.39689 | — | 7.64688 | 11.03083 | 111.21960 | 111.29 |
| vLLM 0.35.0 | All | 3 | 66 | 171.79766 | 121.83654 | 49.96114 | — | 19.28213 | 20.97243 | 212.06065 | 212.27 |
| SGLang 1.0.1 | DND | 0 | 15 | 42.88115 | 28.59687 | 14.28423 | — | 9.21245 | 4.85641 | 56.95205 | 57.04 |
| SGLang 1.0.1 | Light | 0 | 35 | 91.47449 | 66.58500 | 24.88952 | — | 7.15490 | 10.84663 | 109.48018 | 109.55 |
| SGLang 1.0.1 | Etsy | 1 | 35 | 97.67329 | 69.59842 | 28.07485 | — | 7.85166 | 11.12354 | 116.65280 | 116.72 |
| SGLang 1.0.1 | All | 1 | 85 | 232.02893 | 164.78029 | 67.24860 | — | 24.21901 | 26.82658 | 283.08503 | 283.31 |

### P50 per step in milliseconds

| Backend | Task | infer | prefill | decode | vision | capture | exec | step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistent | DND | 841.780 | 504.320 | 163.510 | 158.080 | 550.890 | 264.710 | 1676.660 |
| Persistent | Light | 811.580 | 504.410 | 155.370 | 158.310 | 204.580 | 267.730 | 1344.890 |
| Persistent | Etsy | 870.020 | 503.960 | 168.550 | 158.180 | 220.720 | 269.670 | 1359.810 |
| Persistent | All | 836.860 | 504.320 | 163.540 | 158.230 | 228.950 | 267.610 | 1401.560 |
| Fair-5 | DND | 3188.330 | 2237.635 | 188.020 | 793.865 | 732.930 | 264.705 | 4119.030 |
| Fair-5 | Light | 3278.760 | 2246.140 | 236.500 | 795.230 | 205.250 | 264.390 | 3783.430 |
| Fair-5 | Etsy | 3226.620 | 2240.590 | 188.280 | 795.630 | 238.500 | 277.110 | 3746.860 |
| Fair-5 | All | 3234.050 | 2241.090 | 203.615 | 794.605 | 232.180 | 268.540 | 3786.920 |
| vLLM 0.35.0 | DND | 2564.170 | 1991.900 | 707.640 | — | 553.100 | 321.230 | 3535.770 |
| vLLM 0.35.0 | Light | 2607.810 | 1995.585 | 675.040 | — | 216.915 | 311.260 | 3137.685 |
| vLLM 0.35.0 | Etsy | 2668.290 | 1995.010 | 730.860 | — | 203.370 | 310.830 | 3185.650 |
| vLLM 0.35.0 | All | 2639.360 | 1994.920 | 714.035 | — | 214.210 | 312.845 | 3185.880 |
| SGLang 1.0.1 | DND | 2842.020 | 2097.750 | 833.240 | — | 579.880 | 319.290 | 3788.670 |
| SGLang 1.0.1 | Light | 2655.470 | 1969.200 | 690.010 | — | 205.830 | 305.890 | 3174.800 |
| SGLang 1.0.1 | Etsy | 2789.790 | 2087.710 | 783.780 | — | 221.910 | 310.110 | 3346.680 |
| SGLang 1.0.1 | All | 2715.510 | 1985.100 | 709.710 | — | 215.590 | 308.850 | 3266.330 |

### P95 per step in milliseconds

| Backend | Task | infer | prefill | decode | vision | capture | exec | step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistent | DND | 937.24 | 606.01 | 256.90 | 158.35 | 793.45 | 301.20 | 1896.13 |
| Persistent | Light | 938.14 | 606.06 | 194.71 | 158.44 | 239.55 | 433.19 | 1471.71 |
| Persistent | Etsy | 965.70 | 605.52 | 264.75 | 158.35 | 273.47 | 380.94 | 1584.64 |
| Persistent | All | 946.01 | 606.06 | 255.60 | 158.42 | 770.28 | 383.15 | 1798.51 |
| Fair-5 | DND | 3323.20 | 2239.77 | 289.32 | 794.31 | 1287.69 | 283.42 | 4317.68 |
| Fair-5 | Light | 3309.43 | 2246.80 | 267.03 | 795.93 | 262.13 | 739.58 | 3894.74 |
| Fair-5 | Etsy | 3240.43 | 2243.77 | 203.78 | 796.50 | 291.43 | 362.84 | 3823.49 |
| Fair-5 | All | 3309.39 | 2246.56 | 267.00 | 796.31 | 767.79 | 634.68 | 4234.30 |
| vLLM 0.35.0 | DND | 2781.40 | 1999.99 | 788.76 | — | 804.63 | 354.14 | 3906.46 |
| vLLM 0.35.0 | Light | 2803.47 | 2005.80 | 832.20 | — | 270.00 | 330.69 | 3382.77 |
| vLLM 0.35.0 | Etsy | 3125.60 | 2002.49 | 1130.53 | — | 269.26 | 330.82 | 3630.90 |
| vLLM 0.35.0 | All | 3125.60 | 2004.43 | 1130.53 | — | 733.21 | 351.55 | 3648.25 |
| SGLang 1.0.1 | DND | 3933.42 | 2116.51 | 1816.91 | — | 806.49 | 355.95 | 4972.34 |
| SGLang 1.0.1 | Light | 2756.40 | 2001.89 | 813.30 | — | 230.97 | 322.88 | 3266.33 |
| SGLang 1.0.1 | Etsy | 3286.60 | 2106.42 | 1180.18 | — | 273.65 | 351.06 | 3821.90 |
| SGLang 1.0.1 | All | 3099.36 | 2104.06 | 1007.99 | — | 744.71 | 351.06 | 3873.16 |

## Why the first attempts stalled

The first persistent attempt reached the top panel but emitted no click,
then stopped after six idle steps. Two separate constraints excluded valid
OpenSkydive key tokens.

1. Forge selected individual letters and generic key names. It omitted merged
   tokens such as `LB` (32940), `RB` (28300), `MB` (8152), `Ctrl` (14567) and
   `Enter` (6072). A spelling constructible from ASCII pieces still loses
   the model's logit for the merged token. Forge now includes the whole
   protocol key list in standalone and space-prefixed form within 512 rows.
2. Repacking alone left persistent at 0/3, with nine steps per task. The
   grammar rejected a space at the beginning of a key group even though
   the prompt shows that form and the reference parser splits on whitespace.
   It now accepts one optional leading space followed by a key, preserving
   rejection of empty space-only groups, doubled spaces and trailing spaces.

To isolate the second change, a diagnostic replay reused the first Ubuntu
screenshot with the cursor updated from (960,540) to (1868,45), using the
same corrected lexicon for both binaries. Both predicted (+605,−330) on
turn 1. On turn 2 both predicted (−10,−16), but only the new grammar
admitted and emitted token 38818 (` LB`) in slice 6. Sequential and burst
decoding agreed in each binary. This replay did not actuate a VM or count
toward the scores. We discarded all pre-fix trials and restarted both live
evaluations. No task-specific actions, retries based on score or evaluator
feedback were used to choose the reported trajectories.

## Trajectory drift against vLLM

All six Tokenophobia trajectories diverged on the first motor command.
Across overlapping steps, exact action equality compares displacement,
wheel and all six key groups. The only same-index matches were persistent
Light step 11 and persistent Etsy step 34. Both were zero-displacement
left clicks at different desktop locations. No same-index post-action cursor
matched vLLM. This is a comparison of live trajectories. The archive has
no matching input pixels for a controlled numerical comparison.

The harness logged no parse errors. All tape positions reconciled with
prompt and completion counts, including stateless resets and window eviction.
For every step after the first in each task, the observed cursor matched the
previous position plus the requested motion scaled by 1.5, rounded and
clamped to the desktop. The initial cursor is not logged separately.
The repeated clicks therefore appear in generated actions themselves.
These runs cannot isolate the contributions of timing, JPEG, history,
constrained decoding and numerical differences between engines.

### Persistent

* **Ubuntu Do Not Disturb (DND)**. Step 1 moved (+605,−332) versus
  (+573,−332). Step 2 landed within four desktop pixels of vLLM, but step 3
  clicked the panel again while vLLM moved toward Settings. Persistent
  reached Notifications at steps 12–13 and clicked the switch at (1353,253)
  on steps 15–35. The sampled screenshots show the switch changing state.
  At the cutoff, `gsettings get org.gnome.desktop.notifications show-banners`
  returned `false`. This pass is sensitive to the step limit. vLLM clicked
  at (1353,249) on step 11, then idled and signaled completion on step 13.
* **Chrome light mode (Light)**. Step 1 landed six pixels to the right of
  vLLM. The second move clipped at x=1919 versus vLLM's x=1846. Both clicked
  near Chrome's menu, but on step 6 persistent clicked at (1879,133) while
  vLLM moved toward Settings at (1607,839). Persistent returned to the tab
  strip and clicked (157,37) on steps 8–35. Chrome stayed on the dark new
  tab. vLLM navigated through Settings and Appearance, selected light mode
  on step 16 and signaled completion on step 18.
* **Chrome password manager (Etsy)**. Persistent first moved left to (70,33)
  while vLLM moved right to (1882,63). The first saved persistent frame
  is still the Ubuntu desktop, consistent with a launch race. The paths converged near the password-manager menu
  item at (1366,337) on step 9 versus (1368,337) on vLLM step 7.
  Persistent typed `etsy` on step 17, pressed Enter on 18 and eventually
  clicked (101,43) repeatedly through step 35. vLLM first typed `etsy`
  on step 12 and retried several times. Both passed at the cap. The official
  evaluator compares the active URL to `chrome://password-manager/passwords`
  after stripping the query. It does not verify an Etsy match or any credential.

### Fair-5 stateless

* **DND**. The first move differed by (+7,−4) motor pixels. The step 3
  extra panel click and return trip delayed the Settings click to step 9
  versus step 4 for vLLM. Fair-5 selected Notifications on step 13 and clicked
  the switch once at (1351,250) on step 16. It idled, then signaled completion
  on step 18. Banners were disabled. The last thought alone took 6,994.64 ms
  to decode, above the task's P95 and included in its total.
* **Light**. The first cursor position differed by one pixel vertically.
  Fair-5 clicked near the menu on step 4 instead of repeating the step 3
  click at the same point. On step 6 it idled while vLLM moved toward Settings.
  Steps 7–35 alternated (−104,+420) and (+65,−420), with a click each time.
  At 1.5× desktop scale the rounded horizontal deltas were −156 and +98.
  Each pair shifted the cursor 58 pixels left. The screenshots show Google
  in dark mode, and the evaluator returned dark.
* **Etsy**. The initial frame showed the desktop. Fair-5 clicked the launcher
  on step 2 and reached (1879,138) on step 4. From step 7 it cycled through
  clicks at (1852,174), (1879,138) and (1879,138) again. The sampled frames
  show Google's apps menu over the new tab. It never typed a search.
  The accessibility getter reported no elements, so no matching active URL
  was obtained at step 35.

## Aligned step log

Rows align by step number, without shifting trajectories to match UI events.
Each cell gives the commanded motor displacement (omitted for zero), key
slices and the reported desktop cursor after execution. For example,
`(-10,-16)6L @1853,18` means a left-button press in slice 6 after movement.
Digits 1–6 index slices, L means left button, + inside a key group means a
chord, † marks a thought, and — means the run ended. All wheel deltas were
zero. Idle means no displacement or keys. A repeated relative action at a
different cursor location can have a different effect.

### DND

| Step | Persistent | Fair-5 | vLLM 0.35.0 |
|---|---:|---:|---:|
| 1 | (+605,-332) @1868,42 | (+580,-336) @1830,36 | (+573,-332) @1820,42 |
| 2 | (-10,-16)6L @1853,18 | (+23,-12)6L @1864,18 | (+23,-18)6L @1854,15 |
| 3 | (-10,-1)6L @1838,16 | (-10,+0)6L @1849,18 | (-115,+119) @1682,193 |
| 4 | (-112,+117) @1670,192 | (-115,+119) @1677,196 | (-10,-10)6L @1667,178 |
| 5 | (+112,-117) @1838,16 | (+115,-119) @1849,18 | idle @1667,178 |
| 6 | 6L @1838,16 | (-10,+0)6L @1834,18 | (-1011,-96) @151,34 |
| 7 | (-112,+117) @1670,192 | (-597,+39) @938,76 | (+260,+220) @541,364 |
| 8 | 6L @1670,192 | (+497,+70) @1684,181 | (+22,+16)6L @574,388 |
| 9 | 6L @1670,192 | (-10,+0)6L @1669,181 | idle @574,388 |
| 10 | (+112,-117) @1838,16 | idle @1669,181 | (+541,-86) @1386,259 |
| 11 | (-815,+240) @616,376 | (+135,-100) @1871,31 | (-22,-7)6L @1353,249 |
| 12 | (-10,+3)6L @601,380 | (-860,+238) @581,388 | idle @1353,249 |
| 13 | 6L @601,380 | 4L6L @581,388 | idle† @1353,249 |
| 14 | (+525,-82) @1389,257 | idle @581,388 | — |
| 15 | (-24,-3)6L @1353,253 | (+545,-86) @1399,259 | — |
| 16 | 6L @1353,253 | (-32,-6)6L @1351,250 | — |
| 17 | 6L @1353,253 | idle @1351,250 | — |
| 18 | 6L @1353,253 | idle† @1351,250 | — |
| 19 | 6L @1353,253 | — | — |
| 20 | 6L @1353,253 | — | — |
| 21 | 6L @1353,253 | — | — |
| 22 | 6L @1353,253 | — | — |
| 23 | 6L @1353,253 | — | — |
| 24 | 6L @1353,253 | — | — |
| 25 | 6L @1353,253 | — | — |
| 26 | 6L @1353,253 | — | — |
| 27 | 6L @1353,253 | — | — |
| 28 | 6L @1353,253 | — | — |
| 29 | 6L @1353,253 | — | — |
| 30 | 6L @1353,253 | — | — |
| 31 | 6L @1353,253 | — | — |
| 32 | 6L @1353,253 | — | — |
| 33 | 6L @1353,253 | — | — |
| 34 | 6L @1353,253 | — | — |
| 35 | 6L @1353,253 | — | — |

### Light

| Step | Persistent | Fair-5 | vLLM 0.35.0 |
|---|---:|---:|---:|
| 1 | (-1101,-626) @76,33 | (-1105,-627) @70,32 | (-1105,-626) @70,33 |
| 2 | (+1242,+64) @1919,129 | (+1184,+64) @1846,128 | (+1184,+58) @1846,120 |
| 3 | (-12,+1)6L @1901,131 | (+25,+6)6L @1884,137 | (+21,+10)6L @1878,135 |
| 4 | (-12,+1)6L @1883,133 | (-11,-44)6L @1868,71 | 6L @1878,135 |
| 5 | (-1,-42)6L @1881,70 | (+10,+50)6L @1883,146 | (-10,-40)6L @1863,75 |
| 6 | (-1,+42)6L @1879,133 | idle @1883,146 | (-171,+509) @1607,839 |
| 7 | (-1147,-64) @159,37 | (-104,+420)6L @1727,776 | (+9,+11)6L @1621,855 |
| 8 | (-1,+0)6L @157,37 | (+65,-420)6L @1825,146 | 6L @1621,855 |
| 9 | 6L @157,37 | (-104,+420)6L @1669,776 | idle @1621,855 |
| 10 | 6L @157,37 | (+65,-420)6L @1767,146 | (-979,-331) @153,359 |
| 11 | 6L @157,37 | (-104,+420)6L @1611,776 | 6L @153,359 |
| 12 | 6L @157,37 | (+65,-420)6L @1709,146 | idle @153,359 |
| 13 | 6L @157,37 | (-104,+420)6L @1553,776 | (+751,+1) @1279,361 |
| 14 | 6L @157,37 | (+65,-420)6L @1651,146 | (+10,+0)6L @1294,361 |
| 15 | 6L @157,37 | (-104,+420)6L @1495,776 | (-128,+34) @1102,412 |
| 16 | 6L @157,37 | (+65,-420)6L @1593,146 | (+32,-10)6L @1150,397 |
| 17 | 6L @157,37 | (-104,+420)6L @1437,776 | idle @1150,397 |
| 18 | 6L @157,37 | (+65,-420)6L @1535,146 | idle† @1150,397 |
| 19 | 6L @157,37 | (-104,+420)6L @1379,776 | — |
| 20 | 6L @157,37 | (+65,-420)6L @1477,146 | — |
| 21 | 6L @157,37 | (-104,+420)6L @1321,776 | — |
| 22 | 6L @157,37 | (+65,-420)6L @1419,146 | — |
| 23 | 6L @157,37 | (-104,+420)6L @1263,776 | — |
| 24 | 6L @157,37 | (+65,-420)6L @1361,146 | — |
| 25 | 6L @157,37 | (-104,+420)6L @1205,776 | — |
| 26 | 6L @157,37 | (+65,-420)6L @1303,146 | — |
| 27 | 6L @157,37 | (-104,+420)6L @1147,776 | — |
| 28 | 6L @157,37 | (+65,-420)6L @1245,146 | — |
| 29 | 6L @157,37 | (-104,+420)6L @1089,776 | — |
| 30 | 6L @157,37 | (+65,-420)6L @1187,146 | — |
| 31 | 6L @157,37 | (-104,+420)6L @1031,776 | — |
| 32 | 6L @157,37 | (+65,-420)6L @1129,146 | — |
| 33 | 6L @157,37 | (-104,+420)6L @973,776 | — |
| 34 | 6L @157,37 | (+65,-420)6L @1071,146 | — |
| 35 | 6L @157,37 | (-104,+420)6L @915,776 | — |

### Etsy

| Step | Persistent | Fair-5 | vLLM 0.35.0 |
|---|---:|---:|---:|
| 1 | (-1105,-626) @70,33 | (-1105,-606) @70,63 | (+103,-606) @1882,63 |
| 2 | (+1209,+38) @1884,90 | (-11,+0)6L @54,63 | (-10,+40)6L @1867,123 |
| 3 | (-1,+0)6L @1882,90 | (+1211,+36) @1870,117 | (-10,-28)6L @1852,81 |
| 4 | (-1,+0)6L @1880,90 | (+6,+14)6L @1879,138 | (-137,+166) @1646,330 |
| 5 | (-1,+0)6L @1878,90 | 6L @1879,138 | (-10,+10)6L @1631,345 |
| 6 | (-153,+168) @1648,342 | 6L @1879,138 | (-165,+0) @1383,345 |
| 7 | (+10,-3)6L @1663,338 | (-18,+24)6L @1852,174 | (-10,-5)6L @1368,337 |
| 8 | (-188,+1) @1381,340 | (+18,-24)6L @1879,138 | 6L @1368,337 |
| 9 | (-10,-2)6L @1366,337 | 6L @1879,138 | idle @1368,337 |
| 10 | 6L @1366,337 | (-18,+24)6L @1852,174 | (-282,-106) @945,178 |
| 11 | idle @1366,337 | (+18,-24)6L @1879,138 | (-28,-10)6L @903,163 |
| 12 | (-59,-100) @1278,187 | 6L @1879,138 | 1e2t3s4y @903,163 |
| 13 | (+20,+24)6L @1308,223 | (-18,+24)6L @1852,174 | 2enter3enter @903,163 |
| 14 | 6L @1308,223 | (+18,-24)6L @1879,138 | (-100,-10)6L @753,148 |
| 15 | (-335,-60) @806,133 | 6L @1879,138 | 1e+shift2t3s4y† @753,148 |
| 16 | (-10,+0)6L @791,133 | (-18,+24)6L @1852,174 | 2enter3enter @753,148 |
| 17 | 1e2t3s4y† @791,133 | (+18,-24)6L @1879,138 | 2a+ctrl3a+ctrl @753,148 |
| 18 | 2enter3enter @791,133 | 6L @1879,138 | 1e+shift2t3s4y† @753,148 |
| 19 | (+330,+0) @1286,133 | (-18,+24)6L @1852,174 | 2enter3enter @753,148 |
| 20 | (+17,+0)6L @1312,133 | (+18,-24)6L @1879,138 | (-387,+10)6L @173,163 |
| 21 | (-777,-60) @146,43 | 6L @1879,138 | (-10,+20)6L @158,193 |
| 22 | (-10,+0)6L @131,43 | (-18,+24)6L @1852,174 | 2a+ctrl3a+ctrl @158,193 |
| 23 | (-10,+0)6L @116,43 | (+18,-24)6L @1879,138 | 1e+shift2t3s4y @158,193 |
| 24 | (-10,+0)6L @101,43 | 6L @1879,138 | 2enter3enter @158,193 |
| 25 | 6L @101,43 | (-18,+24)6L @1852,174 | (+425,-42) @796,130 |
| 26 | 6L @101,43 | (+18,-24)6L @1879,138 | (-10,+3)6L @781,134 |
| 27 | 6L @101,43 | 6L @1879,138 | 1e+shift2t3s4y† @781,134 |
| 28 | 6L @101,43 | (-18,+24)6L @1852,174 | 2enter3enter @781,134 |
| 29 | 6L @101,43 | (+18,-24)6L @1879,138 | 2a+ctrl3a+ctrl @781,134 |
| 30 | 6L @101,43 | 6L @1879,138 | 1e+shift2t3s4y† @781,134 |
| 31 | 6L @101,43 | (-18,+24)6L @1852,174 | 2enter3enter @781,134 |
| 32 | 6L @101,43 | (+18,-24)6L @1879,138 | (-397,+10)6L @185,149 |
| 33 | 6L @101,43 | 6L @1879,138 | (-100,-60)6L @35,59 |
| 34 | 6L @101,43 | (-18,+24)6L @1852,174 | 6L @35,59 |
| 35 | 6L @101,43 | (+18,-24)6L @1879,138 | 2esc3esc @35,59 |

## Reproduction

The M7-A branch fast-forwarded main from `7abeead` to `8eee32b`. Both Release
presets built cleanly with GCC 15.3.1, CUDA 13.3.73 and Ninja, with zero build
warnings or errors. Portable targets were sm_80/89/90/100/120, compile only.
The grammar change was rebuilt on both presets. The native motor and IPC tests
passed with the corrected lexicon. The IPC audit reported zero post-SEAL
allocations and zero bytes of VRAM drift. The Forge compact-head test verified
bit-exact BF16 rows. All 10 mock IPC tests passed in the OSWorld virtualenv.

From the repository root, with the local checkpoint and patched sibling bench
harness installed, the following uses the CTest setup's single Forge pack for
both runs. The live investigation required one replacement of the original
incomplete lexicon. The final runs shared SHA-256
`8c0f9b17b83233553c544a517b0481be2e435142d1b271665cbc7a0b80ae56a1`.

```bash
set -e
for preset in native-perf portable-multiarch; do
  cmake --preset "$preset"
  cmake --build --preset "$preset" --clean-first -j 4
done
ctest --preset native-perf -R '^tp_m(2_motor|7_serve_ipc)_e2e$'
cp build/native-perf/gate2/motor.tplexicon /tmp/tp_osworld_motor.tplexicon
engine="$PWD/build/native-perf/tp_engine"
cd ../bench
export OSWORLD_DOCKER_LOCAL_IMAGE=local/osworld-virgl
export OSWORLD_DISK=/home/dry/data/OSWorld/local-vm/Ubuntu.qcow2
export OSWORLD_DOCKER_NETWORK=user
test "$(cat /sys/class/drm/renderD128/device/vendor)" = 0x1002
test "$(docker info --format '{{.DefaultRuntime}}')" = runc
umask 077
run_osworld_mode() {
  local mode=$1
  shift
  /home/dry/data/OSWorld/.venv/bin/python -u osworld_runner.py \
    --backend tokenophobia --backend-name "tokenophobia-$mode" \
    --tp-bin "$engine" --tp-lexicon /tmp/tp_osworld_motor.tplexicon \
    --tp-mode "$mode" --history-frames 5 --max-steps 35 --settle-s 0.0 \
    --tasks os/f9be0997-4b7c-45c5-b05c-4612b44a6118 \
      chrome/93eabf48-6a27-4cb6-b963-7d5fe1e0d3a9 \
      chrome/12086550-11c0-466b-b367-1d9e75b3910e \
    --out-json "$PWD/tokenophobia_${mode}_results.json" \
    --screenshots-dir "/tmp/tp_osworld_$mode" "$@"
}
run_osworld_mode persistent
run_osworld_mode stateless --tp-jpeg-roundtrip
docker ps --filter ancestor=local/osworld-virgl
```
