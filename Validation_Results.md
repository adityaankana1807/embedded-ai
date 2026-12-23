# Validation results
All code cells ran successfully in a local Python CPU process, with the non-interactive Agg plotting backend. No physical devices, cloud network probes or real sensor data were used. This is not a claim that Colab itself was executed. Host timings naturally vary.

**Environment:** Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, Matplotlib 3.10.8, scikit-learn 1.8.0.

## Experiment 1: actual sample run
Test accuracy: 92.00%

```text
network architecture  mean_ms  median_ms   p95_ms  up_bytes  deadline_pct  required_up_mbps  up_mbps  uplink_overload
    Fast        Cloud   42.653     42.549   49.823     65536         100.0             5.243     30.0            False
    Fast         Edge   20.981     20.653   22.732        64         100.0             0.005     30.0            False
Moderate        Cloud  164.552    164.347  178.885     65536           0.0             5.243      5.0             True
Moderate         Edge   20.981     20.653   22.732        64         100.0             0.005      5.0            False
    Weak        Cloud 1188.704   1188.450 1226.957     65536           0.0             5.243      0.5             True
    Weak         Edge   20.981     20.653   22.732        64         100.0             0.005      0.5            False
Upstream data reduction per request: 99.90%
```

Under these specific assumptions, the moderate and weak cloud links have offered load above capacity, making the simulated latency optimistic. Offline behavior is a distinct case. All results for transmitted bytes and network latency are analytical/Monte Carlo estimates, not actual network measurements.

## Experiment 2: actual sample run
### Static model attributes and held-out accuracy
```text
model  d  h  classes  params  param_bytes  macs_per_sample  accuracy_pct
Tiny-16 64 16        4    1108         4432             1088         90.25
Wide-64 64 64        4    4420        17680             4352         93.50
```

### Runtime-only measured timings (illustrative; not hardware timings)
```text
MEASURED ON CURRENT PYTHON HOST ONLY
  model  batch  mean_ms  p50_ms  p95_ms  samples_per_s
Tiny-16      1  0.00585 0.00520 0.00566   1.709535e+05
Tiny-16      8  0.00858 0.00557 0.01074   9.327629e+05
Tiny-16     32  0.00845 0.00699 0.01202   3.788637e+06
Wide-64      1  0.00641 0.00538 0.00640   1.559722e+05
Wide-64      8  0.01029 0.00659 0.01442   7.771831e+05
Wide-64     32  0.01207 0.00953 0.01670   2.651370e+06
```

### Hypothetical device results
```text
device   model  batch  modeled_ram_kib  available_ram_kib  feasible  sim_batch_ms  sim_samples_per_s  deadline_met  accuracy_pct
        Virtual MCU Tiny-16      1           4.6562               12.0      True        1.5880           629.7229          True         90.25
        Virtual MCU Tiny-16      8           6.9531               12.0      True        9.2040           869.1873          True         90.25
        Virtual MCU Tiny-16     32          14.8281               12.0     False           NaN                NaN         False         90.25
        Virtual MCU Wide-64      1          17.7812               12.0     False           NaN                NaN         False         93.50
        Virtual MCU Wide-64      8          21.3906               12.0     False           NaN                NaN         False         93.50
        Virtual MCU Wide-64     32          33.7656               12.0     False           NaN                NaN         False         93.50
   Virtual Edge CPU Tiny-16      1           4.6562              128.0      True        0.2218          4509.3795          True         90.25
   Virtual Edge CPU Tiny-16      8           6.9531              128.0      True        0.3741         21385.7998          True         90.25
   Virtual Edge CPU Tiny-16     32          14.8281              128.0      True        0.8963         35701.5352          True         90.25
   Virtual Edge CPU Wide-64      1          17.7812              128.0      True        0.2870          3483.8350          True         93.50
   Virtual Edge CPU Wide-64      8          21.3906              128.0      True        0.8963          8925.3838          True         93.50
   Virtual Edge CPU Wide-64     32          33.7656              128.0      True        2.9853         10719.2625          True         93.50
Virtual Accelerator Tiny-16      1           4.6562             1024.0      True        0.8022          1246.6092          True         90.25
Virtual Accelerator Tiny-16      8           6.9531             1024.0      True        0.8174          9787.0341          True         90.25
Virtual Accelerator Tiny-16     32          14.8281             1024.0      True        0.8696         36797.1740          True         90.25
Virtual Accelerator Wide-64      1          17.7812             1024.0      True        0.8087          1236.5464          True         93.50
Virtual Accelerator Wide-64      8          21.3906             1024.0      True        0.8696          9199.2935          True         93.50
Virtual Accelerator Wide-64     32          33.7656             1024.0      True        1.0785         29670.0688          True         93.50
```

The simulated memory figure counts model parameter and approximate activation arrays only; it is not a device certification. Both notebooks generated CSV files without errors.
