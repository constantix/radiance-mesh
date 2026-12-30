# radiance-mesh benchmark results

## hy41-flash-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `V3` | - | 6707 t/s (9.80s) | - | 97.8 t/s (22.59ms) | 108.0 t/s (22.74ms) | - | - | C16: 694.0 (28.65ms) / C32: 1174.8 (32.59ms) / C64: 1644.1 (46.14ms) |
| `V5` | - | - | - | 98.0 t/s (22.55ms) | 108.3 t/s (22.68ms) | - | - | C16: 711.7 (27.94ms) / C32: 1188.9 (32.50ms) / C64: 1640.7 (46.66ms) |

## hy41-flash-pp2-2022

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `V5` | - | - | - | 98.6 t/s (22.41ms) | 108.9 t/s (22.54ms) | - | - | C16: 672.4 (28.73ms) / C32: 1151.8 (33.24ms) / C64: 1611.9 (47.50ms) |

## hy41-flash-tp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `V3` | - | 1144 t/s (58.87s) | - | 58.5 t/s (37.77ms) | 58.0 t/s (42.39ms) | - | - | - |
| `V5` | - | - | - | 58.0 t/s (38.10ms) | 57.5 t/s (42.73ms) | - | - | - |

## hy41-flash-tp2-cputail

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `V5` | - | - | - | 66.8 t/s (33.07ms) | 67.3 t/s (36.49ms) | - | - | - |

## hy41-flash-tp4

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `V3` | - | 5420 t/s (12.51s) | - | 142.5 t/s (15.70ms) | 157.4 t/s (15.79ms) | - | - | C32: 1414.8 (50.79ms) / C64: 1922.4 (74.76ms) |
| `V5` | - | - | - | 143.0 t/s (15.64ms) | 158.1 t/s (15.73ms) | - | - | C32: 1421.2 (48.03ms) / C64: 1947.8 (71.29ms) |

## muse-glimmer-iq6r-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.14.0+mesh-v3` | 11756 t/s (4.63s) | - | 5709 t/s (23.06s) | 115.7 t/s (23.44ms) | 160.3 t/s (23.61ms) | 281.7 t/s (28.40ms) | 389.9 t/s (27.79ms) | C16: 438.3 (51.61ms) / C4: 353.1 (17.43ms) / C8: 454.0 (24.68ms) |

## nemochonk-flash-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.12.0+mesh` | - | 2126 t/s (47.31s) | - | 93.5 t/s (42.80ms) | 70.9 t/s (35.73ms) | 53.4 t/s (50.47ms) | - | C2: 95.3 (44.52ms) |
| `2.12.1+mesh` | - | 2906 t/s (23.10s) | - | 142.0 t/s (49.07ms) | 76.5 t/s (35.38ms) | 50.7 t/s (48.51ms) | - | C2: 80.0 (50.44ms) |
| `2.12.1+mesh-v2` | - | 3114 t/s (21.55s) | - | 85.4 t/s (35.26ms) | 138.4 t/s (35.30ms) | 48.1 t/s (54.30ms) | - | C2: 79.3 (58.71ms) |
| `2.14.0+mesh` | - | 3251 t/s (20.74s) | - | 74.6 t/s (37.99ms) | 140.7 t/s (35.51ms) | 57.4 t/s (51.27ms) | - | C2: 91.6 (53.34ms) |

## nemochonk-nano-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.12.0+mesh` | 15756 t/s (2.09s) | - | 16783 t/s (8.09s) | 330.8 t/s (16.12ms) | 407.4 t/s (16.98ms) | 127.8 t/s (14.84ms) | 147.5 t/s (15.50ms) | C4: 436.1 (18.14ms) |
| `2.12.1+mesh` | 15499 t/s (2.13s) | - | 16504 t/s (8.21s) | 330.7 t/s (16.13ms) | 407.6 t/s (16.97ms) | 136.3 t/s (14.91ms) | 158.1 t/s (15.27ms) | C4: 461.4 (17.49ms) |
| `2.12.1+mesh-v2` | 15681 t/s (2.10s) | - | 16748 t/s (8.08s) | 343.2 t/s (15.87ms) | 412.7 t/s (16.76ms) | 132.9 t/s (14.70ms) | 159.5 t/s (15.00ms) | C4: 496.1 (17.73ms) |
| `2.14.0+mesh` | 15799 t/s (2.09s) | - | 18770 t/s (7.94s) | 134.3 t/s (13.71ms) | 421.9 t/s (16.40ms) | 136.2 t/s (14.13ms) | 153.1 t/s (14.79ms) | C4: 465.6 (16.91ms) |

## qfn-iq5r-v4-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.10.1+mesh` | 9430 t/s (4.21s) | - | 12752 t/s (12.00s) | 220.4 t/s (16.61ms) | - | 222.3 t/s (17.19ms) | 224.7 t/s (17.80ms) | C32: 1571.7 (17.55ms) / C8: 788.8 (10.44ms) |
| `2.12.0+mesh` | 9404 t/s (4.22s) | - | 12785 t/s (11.97s) | 219.2 t/s (16.96ms) | - | 196.3 t/s (18.11ms) | 265.6 t/s (18.18ms) | C32: 1560.2 (25.00ms) / C8: 671.8 (11.44ms) |
| `2.12.1+mesh` | 9305 t/s (4.26s) | - | 13171 t/s (11.48s) | 205.9 t/s (17.27ms) | 221.7 t/s (17.49ms) | 221.9 t/s (18.31ms) | 192.8 t/s (18.19ms) | C32: 1594.4 (24.55ms) / C8: 721.7 (13.11ms) |
| `2.12.1+mesh-v2` | 8040 t/s (4.20s) | - | 12875 t/s (11.73s) | 214.3 t/s (16.59ms) | 230.9 t/s (16.80ms) | 231.3 t/s (17.85ms) | 201.1 t/s (17.43ms) | C32: 1546.3 (26.79ms) / C8: 717.5 (15.68ms) |
| `2.14.0+mesh` | 7930 t/s (4.27s) | - | 12986 t/s (11.59s) | 193.9 t/s (17.37ms) | 235.5 t/s (15.31ms) | 267.4 t/s (15.95ms) | 236.3 t/s (16.17ms) | C32: 1574.4 (18.88ms) / C8: 757.0 (9.84ms) |

## qfn-iqr-v4-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.10.1+mesh` | 10487 t/s (3.82s) | - | 13163 t/s (11.62s) | 244.5 t/s (13.98ms) | - | 264.0 t/s (14.69ms) | 221.1 t/s (13.95ms) | C32: 1983.4 (18.45ms) / C8: 781.2 (8.92ms) |
| `2.12.0+mesh` | 10452 t/s (3.83s) | - | 13132 t/s (11.65s) | 237.8 t/s (15.77ms) | - | 243.5 t/s (16.69ms) | 225.5 t/s (17.20ms) | C32: 1902.1 (19.45ms) / C8: 769.1 (9.36ms) |
| `2.12.1+mesh` | 10432 t/s (3.82s) | - | 13548 t/s (11.14s) | 221.6 t/s (14.81ms) | 225.0 t/s (14.97ms) | 219.3 t/s (15.36ms) | 243.7 t/s (16.16ms) | C32: 1881.7 (21.02ms) / C8: 823.5 (12.01ms) |
| `2.12.1+mesh-v2` | 8913 t/s (3.79s) | - | 13234 t/s (11.41s) | 228.6 t/s (14.18ms) | 236.1 t/s (14.27ms) | 215.6 t/s (15.03ms) | 232.7 t/s (14.86ms) | C32: 1822.9 (16.05ms) / C8: 794.1 (9.24ms) |
| `2.14.0+mesh` | 10564 t/s (3.79s) | - | 13292 t/s (11.31s) | 222.9 t/s (13.67ms) | 245.0 t/s (11.48ms) | 256.5 t/s (12.47ms) | 245.1 t/s (12.58ms) | C32: 1948.1 (20.03ms) / C8: 899.9 (10.17ms) |
| `2.14.0+mesh-v2` | 10507 t/s (3.85s) | - | 13077 t/s (11.51s) | 193.6 t/s (16.32ms) | 262.3 t/s (14.35ms) | 227.4 t/s (15.01ms) | 227.2 t/s (15.22ms) | C32: 1973.3 (13.90ms) / C8: 865.9 (7.78ms) |

## qfn-iqr-v4-tp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.14.0+mesh-v2` | 4798 t/s (7.44s) | - | 5828 t/s (23.99s) | 118.8 t/s (28.35ms) | 232.9 t/s (15.93ms) | 186.7 t/s (18.53ms) | 169.1 t/s (20.73ms) | C16: 1096.5 (40.09ms) / C4: 483.1 (18.50ms) / C8: 675.5 (26.33ms) |

## qfn-iqr-v4-tp4

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.14.0+mesh-v2` | 7391 t/s (4.64s) | - | 7494 t/s (18.80s) | 211.7 t/s (15.71ms) | 259.1 t/s (12.20ms) | 286.8 t/s (12.75ms) | 276.2 t/s (12.70ms) | C16: 1239.7 (39.72ms) / C4: 538.1 (21.75ms) / C8: 808.6 (30.99ms) |

## qwen4-iq6r-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.10.1+mesh` | 38391 t/s (1.42s) | - | 29720 t/s (5.50s) | 348.3 t/s (7.91ms) | - | 370.7 t/s (8.53ms) | 457.9 t/s (8.88ms) | C32: 2707.9 (12.89ms) / C8: 1378.6 (7.22ms) |
| `2.12.0+mesh` | 35694 t/s (1.44s) | - | 28996 t/s (5.57s) | 317.6 t/s (8.38ms) | - | 325.6 t/s (9.04ms) | 411.8 t/s (9.87ms) | C32: 2226.3 (19.78ms) / C8: 1243.6 (8.39ms) |
| `2.12.1+mesh` | 35076 t/s (1.44s) | - | 29343 t/s (5.34s) | 268.3 t/s (8.22ms) | 385.3 t/s (8.30ms) | 350.2 t/s (9.03ms) | 330.1 t/s (9.12ms) | C32: 2158.3 (20.76ms) / C8: 1306.2 (7.45ms) |
| `2.12.1+mesh-v2` | 34695 t/s (1.45s) | - | 29220 t/s (5.37s) | 275.1 t/s (8.02ms) | 396.9 t/s (8.06ms) | 305.2 t/s (8.92ms) | 320.7 t/s (9.18ms) | C32: 2289.9 (16.53ms) / C8: 1299.0 (7.47ms) |
| `2.14.0+mesh` | 36458 t/s (1.41s) | - | 29271 t/s (5.34s) | 271.3 t/s (8.14ms) | 410.2 t/s (7.80ms) | 270.4 t/s (8.45ms) | 355.1 t/s (8.79ms) | C32: 2237.9 (17.08ms) / C8: 1285.3 (7.43ms) |

## Vision benchmarks (keep-alive, `--vision-tower-placement ram`)

| Model | Version | 128x128 ttft (wall) | 1024x1024 cold ttft (wall) | 1024x1024 repeat ttft (wall) | cache hit |
|---|---|---|---|---|---|
| muse-glimmer-iq6r-pp2 | `2.14.0+mesh-v3` | 0.16s (0.55s) | 0.74s (1.05s) | 0.76s (1.05s) | no |
| nemochonk-flash-pp2 | `2.12.1+mesh` | 0.99s (3.35s) | 1.84s (3.38s) | 0.89s (1.62s) | yes |
| nemochonk-flash-pp2 | `2.12.1+mesh-v2` | 1.05s (3.30s) | 1.86s (3.37s) | 0.95s (1.69s) | yes |
| nemochonk-flash-pp2 | `2.14.0+mesh` | 0.99s (3.35s) | 1.82s (3.49s) | 0.89s (1.65s) | yes |
