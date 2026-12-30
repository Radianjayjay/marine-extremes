# OISST marine heatwave benchmark

[6 paired measurements](precision.csv) · [Global event matches](global-agreement.json) · [48 archived runs](runs.csv) · [Sample agreement and field differences](agreement.json) · [Chart generator](figures.py)

## Input precision on global OISST

The two marine-extremes rows compare input precision. The other tools ran on node02 or node04, as recorded in [runs.csv](runs.csv). The older marine-extremes cluster measurement is retained only in the archive table and CSV.

Both configurations used eight pinned physical cores, a 12 GB budget, `compat="m_mhw"`, preloading and in-memory output. The 1982–2025 daily 1° OISST run detected high events against a fixed 1982–2011 baseline. Only `working_dtype` changed. CF decoding, kernel arithmetic and floating-point event outputs stayed in float64. Each group ran three times in separate processes, sequentially, without clearing the OS cache.

| Input buffers | Median wall time [range] (s) | Median peak PSS (GiB) | Events | Exact matches with m_mhw detectc_cpu |
| :-- | --: | --: | --: | --: |
| float32 (default) | 13.49 [13.45–13.50] | 5.07 | 4,344,043 | 4,336,896 |
| float64 (optional) | 14.93 [14.92–15.03] | 8.88 | 4,344,899 | 4,344,897 |

Wall time spans startup through exit. Peak PSS is sampled across the process tree every 0.1 s. The global match counts come from separate event-level checks. Each match requires the same grid cell and both dates. Comparing float32 with float64 directly, 6,105 cells had different event lists and 1,532 had different counts. The archived cluster runs below used different hardware and should be compared separately.

## Archived global performance

These archived runs used float32 input buffers for marine-extremes (the current default). Pass `working_dtype="float64"` when you need lossless double-precision input buffers after CF decoding.

The input was daily NOAA OISST on a global 1° grid from 1982 through 2025 (16,071 days), with a fixed 1982–2011 baseline. Each workflow had eight physical cores on an exclusive compute node. Only one workflow ran on a node at a time. CPU affinity covered the full process tree. The MATLAB `m_mhw` function `detectc` had no explicit thread count.

Each row gives the median of three completed runs, with minimum and maximum elapsed times in brackets. Wall time includes startup, reads, detection, any output and process exit. Memory is the median of the three sampled peak values of proportional set size (PSS) across the process tree. The charts use a logarithmic time axis. Desktop memory bars start at zero and share a 22 GiB scale.

| Implementation | Output | Node | Wall time (s) | Peak PSS (GiB) | Events |
| :-- | :-- | :-- | --: | --: | --: |
| marine-extremes | Memory | 02 | 16.32 [16.32–16.47] | 4.79 | 4,344,043 |
| m_mhw detectc_cpu | Memory | 04 | 19.07 [18.72–20.88] | 12.19 | 4,344,899 |
| heatwave3 | Event files | 04 | 54.73 [54.63–61.21] | 10.82 | 4,382,187 |
| m_mhw detectc | Memory | 04 | 104.09 [97.88–153.74] | 12.19 | 4,344,899 |
| mhw-detect | Event and intermediate files | 04, 02 | 1,274.08 [1,259.51–1,389.70] | 4.33 | 3,617,560 |
| marineHeatWaves.py | Count only | 02 | 1,318.98 [1,314.93–1,352.29] | 12.93 | 4,382,680 |
| heatwaveR | Memory | 04 | 1,416.46 [1,403.07–1,599.53] | 20.99 | 4,382,104 |

The marine-extremes row uses `compat="m_mhw"`, `io_strategy="preread"` and an 8 GB memory budget. The CSV includes the other nine marine-extremes configurations, including NetCDF output. Detection definitions, file writes, nodes and uncontrolled cache state affect these timings. The ranges describe observed variation.

The mhw-detect median combines two runs on node04 with one on node02. The marineHeatWaves.py driver joined the worker pool, flushed the count and exited explicitly to avoid a crash during interpreter shutdown. The timed heatwaveR process reported 0.5.5. The separate agreement sample used results labeled 1.0.0. The CSV records versions where available and SHA-256 hashes of source records and logs.

## Event agreement

[English chart](../../docs/figures/oisst-agreement-en.svg) · [中文图表](../../docs/figures/oisst-agreement-zh.svg)

The comparison uses 500 ocean grid cells with complete series, covering 8,035,500 cell-days. The reference consists of 51,533 events detected by marine-extremes with `compat="m_mhw"`, the same setting used for the global benchmark. A match requires an identical grid cell, start date and end date. The chart plots the number of reference events without such a match on a linear scale starting at zero. An event shifted by one day counts as unmatched even when most days overlap.

| Implementation | Peer events | Matched | Unmatched reference events | Match rate | Cell-day Jaccard |
| :-- | --: | --: | --: | --: | --: |
| m_mhw detectc_cpu | 51,533 | 51,533 | 0 | 100.00% | 100.0000% |
| marineHeatWaves.py | 51,963 | 47,926 | 3,607 | 93.00% | 98.8532% |
| heatwave3 | 51,978 | 47,894 | 3,639 | 92.94% | 98.8271% |
| heatwaveR | 51,978 | 47,894 | 3,639 | 92.94% | 98.8271% |
| mhw-detect | 42,735 | 38,368 | 13,165 | 74.45% | 79.2943% |

Cell-day Jaccard divides the number of cell-days marked as heatwaves by both implementations by the number marked by either one. These metrics measure agreement between implementations on this heatwave sample. They do not establish ground truth or cover other variables or cold spells.

All 51,533 sample events matched `m_mhw detectc_cpu` on location, dates, duration and maximum category. Both tools read the same predecoded float32 sample. All 8,035,500 values matched the global data decoded to float32 at the sampled locations.

The chart reads `agreement_vs_m_mhw` in [agreement.json](agreement.json). The file also retains the earlier standard-mode comparisons and temperature strata for reference.

## Global agreement with optional float64 input buffers

A separate, untimed run read the original packed file directly with `compat="m_mhw"`, `io_strategy="preread"`, and `working_dtype="float64"`. The preread budget was 12 GB. Both marine-extremes and `m_mhw detectc_cpu` returned 4,344,899 events. Grid cell, start date and end date matched for 4,344,897 events. One start and one end differed by a day. This check uses the saved MATLAB event list and is separate from the 500-cell sample and historical performance measurements.

## Why single and double input buffers differed by 856

The timed workflows read packed int16 temperatures directly. With the default `working_dtype="float32"`, temperatures are rounded to float32 before detection. MATLAB `ncread` applied the stored scale factor in double precision. Rounding can move a value across the inclusive 90th-percentile threshold, changing run lengths and whether neighboring runs merge.

A separate local check with MATLAB R2025b and the benchmark's `m_mhw detectc_cpu` source reproduced both global totals. The table below compares events by grid cell and both dates against the 4,344,899 MATLAB events. These checks do not change the timings above.

| marine-extremes input | Events | Exact matches | Only in marine-extremes | Only in m_mhw |
| :-- | --: | --: | --: | --: |
| Original file, default (`working_dtype="float32"`) | 4,344,043 | 4,336,896 | 7,147 | 8,003 |
| Decoded and buffered in `float64` (`working_dtype="float64"`) | 4,344,899 | 4,344,897 | 2 | 2 |
| Same values rounded to float32, then promoted to float64 | 4,344,043 | 4,336,896 | 7,147 | 8,003 |

For the last two rows, we masked the fill code before scaling, used the file's stored scale factor and held the detector and float64 working precision fixed. Rounding the input reproduced every original marine-extremes event. Promoting already rounded temperatures to float64 cannot recover the lost precision.

The net difference is 8,003 − 7,147 = 856. The unmatched sets include date shifts. For example, at 78°S, 166°E on 1993-10-15 the double-precision temperature equaled its threshold. After rounding, the temperature fell about 1.15 × 10⁻⁸ °C below its recalculated threshold and the event started a day later.

With double-precision decoding, counts agreed at every grid cell. Two boundaries still differed by one day, at 67°S, 167°W on 2012-01-11 and 65°S, 25°W on 2002-01-11. On those dates the temperature equaled the marine-extremes threshold. The MATLAB thresholds were higher by about 2.08 × 10⁻¹⁷ and 1.39 × 10⁻¹⁷ °C, respectively.

To regenerate the English and Chinese SVGs from the included records, run `python benchmarks/oisst-8core/figures.py` from the repository root. No external packages are required.
