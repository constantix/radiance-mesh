# radiance-mesh benchmark results

## qfn-iq5r-v4-pp2

| Version | 32K prefill | 128K prefill | C=1 dec | 32K-depth dec | 64K-depth dec | C=8 agg | C=32 agg |
|---|---|---|---|---|---|---|---|
| `2.10.1+mesh` | 9430 t/s (4.21s) | 12752 t/s (12.00s) | 220.4 t/s (16.61ms) | 222.3 t/s (17.19ms) | 224.7 t/s (17.80ms) | 788.8 t/s (10.44ms) | 1571.7 t/s (17.55ms) |
| `2.12.0+mesh` | 9404 t/s (4.22s) | 12785 t/s (11.97s) | 219.2 t/s (16.96ms) | 196.3 t/s (18.11ms) | 265.6 t/s (18.18ms) | 671.8 t/s (11.44ms) | 1560.2 t/s (25.00ms) |

## qfn-iqr-v4-pp2

| Version | 32K prefill | 128K prefill | C=1 dec | 32K-depth dec | 64K-depth dec | C=8 agg | C=32 agg |
|---|---|---|---|---|---|---|---|
| `2.10.1+mesh` | 10487 t/s (3.82s) | 13163 t/s (11.62s) | 244.5 t/s (13.98ms) | 264.0 t/s (14.69ms) | 221.1 t/s (13.95ms) | 781.2 t/s (8.92ms) | 1983.4 t/s (18.45ms) |
| `2.12.0+mesh` | 10452 t/s (3.83s) | 13132 t/s (11.65s) | 237.8 t/s (15.77ms) | 243.5 t/s (16.69ms) | 225.5 t/s (17.20ms) | 769.1 t/s (9.36ms) | 1902.1 t/s (19.45ms) |

## qwen4-iq6r-pp2

| Version | 32K prefill | 128K prefill | C=1 dec | 32K-depth dec | 64K-depth dec | C=8 agg | C=32 agg |
|---|---|---|---|---|---|---|---|
| `2.10.1+mesh` | 38391 t/s (1.42s) | 29720 t/s (5.50s) | 348.3 t/s (7.91ms) | 370.7 t/s (8.53ms) | 457.9 t/s (8.88ms) | 1378.6 t/s (7.22ms) | 2707.9 t/s (12.89ms) |
| `2.12.0+mesh` | 35694 t/s (1.44s) | 28996 t/s (5.57s) | 317.6 t/s (8.38ms) | 325.6 t/s (9.04ms) | 411.8 t/s (9.87ms) | 1243.6 t/s (8.39ms) | 2226.3 t/s (19.78ms) |
