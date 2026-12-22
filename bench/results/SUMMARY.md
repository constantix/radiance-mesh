# radiance-mesh benchmark results

## nemochonk-flash-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.12.0+mesh` | - | 2126 t/s (47.31s) | - | 93.5 t/s (42.80ms) | 70.9 t/s (35.73ms) | 53.4 t/s (50.47ms) | - | C2: 95.3 (44.52ms) |
| `2.12.1+mesh` | - | 2906 t/s (23.10s) | - | 142.0 t/s (49.07ms) | 76.5 t/s (35.38ms) | 50.7 t/s (48.51ms) | - | C2: 80.0 (50.44ms) |

## nemochonk-nano-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.12.0+mesh` | 15756 t/s (2.09s) | - | 16783 t/s (8.09s) | 330.8 t/s (16.12ms) | 407.4 t/s (16.98ms) | 127.8 t/s (14.84ms) | 147.5 t/s (15.50ms) | C4: 436.1 (18.14ms) |
| `2.12.1+mesh` | 15499 t/s (2.13s) | - | 16504 t/s (8.21s) | 330.7 t/s (16.13ms) | 407.6 t/s (16.97ms) | 136.3 t/s (14.91ms) | 158.1 t/s (15.27ms) | C4: 461.4 (17.49ms) |

## qfn-iq5r-v4-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.10.1+mesh` | 9430 t/s (4.21s) | - | 12752 t/s (12.00s) | 220.4 t/s (16.61ms) | - | 222.3 t/s (17.19ms) | 224.7 t/s (17.80ms) | C32: 1571.7 (17.55ms) / C8: 788.8 (10.44ms) |
| `2.12.0+mesh` | 9404 t/s (4.22s) | - | 12785 t/s (11.97s) | 219.2 t/s (16.96ms) | - | 196.3 t/s (18.11ms) | 265.6 t/s (18.18ms) | C32: 1560.2 (25.00ms) / C8: 671.8 (11.44ms) |
| `2.12.1+mesh` | 9305 t/s (4.26s) | - | 13171 t/s (11.48s) | 205.9 t/s (17.27ms) | 221.7 t/s (17.49ms) | 221.9 t/s (18.31ms) | 192.8 t/s (18.19ms) | C32: 1594.4 (24.55ms) / C8: 721.7 (13.11ms) |

## qfn-iqr-v4-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.10.1+mesh` | 10487 t/s (3.82s) | - | 13163 t/s (11.62s) | 244.5 t/s (13.98ms) | - | 264.0 t/s (14.69ms) | 221.1 t/s (13.95ms) | C32: 1983.4 (18.45ms) / C8: 781.2 (8.92ms) |
| `2.12.0+mesh` | 10452 t/s (3.83s) | - | 13132 t/s (11.65s) | 237.8 t/s (15.77ms) | - | 243.5 t/s (16.69ms) | 225.5 t/s (17.20ms) | C32: 1902.1 (19.45ms) / C8: 769.1 (9.36ms) |
| `2.12.1+mesh` | 10432 t/s (3.82s) | - | 13548 t/s (11.14s) | 221.6 t/s (14.81ms) | 225.0 t/s (14.97ms) | 219.3 t/s (15.36ms) | 243.7 t/s (16.16ms) | C32: 1881.7 (21.02ms) / C8: 823.5 (12.01ms) |

## qwen4-iq6r-pp2

| Version | 32K prefill | 64K prefill | 128K prefill | C=1 prose | C=1 code | 32K-depth dec | 64K-depth dec | conc agg |
|---|---|---|---|---|---|---|---|---|
| `2.10.1+mesh` | 38391 t/s (1.42s) | - | 29720 t/s (5.50s) | 348.3 t/s (7.91ms) | - | 370.7 t/s (8.53ms) | 457.9 t/s (8.88ms) | C32: 2707.9 (12.89ms) / C8: 1378.6 (7.22ms) |
| `2.12.0+mesh` | 35694 t/s (1.44s) | - | 28996 t/s (5.57s) | 317.6 t/s (8.38ms) | - | 325.6 t/s (9.04ms) | 411.8 t/s (9.87ms) | C32: 2226.3 (19.78ms) / C8: 1243.6 (8.39ms) |
| `2.12.1+mesh` | 35076 t/s (1.44s) | - | 29343 t/s (5.34s) | 268.3 t/s (8.22ms) | 385.3 t/s (8.30ms) | 350.2 t/s (9.03ms) | 330.1 t/s (9.12ms) | C32: 2158.3 (20.76ms) / C8: 1306.2 (7.45ms) |

## Vision benchmarks (keep-alive, `--vision-tower-placement ram`)

| Model | Version | 128x128 ttft (wall) | 1024x1024 cold ttft (wall) | 1024x1024 repeat ttft (wall) | cache hit |
|---|---|---|---|---|---|
| nemochonk-flash-pp2 | `2.12.1+mesh` | 0.99s (3.35s) | 1.84s (3.38s) | 0.89s (1.62s) | yes |
