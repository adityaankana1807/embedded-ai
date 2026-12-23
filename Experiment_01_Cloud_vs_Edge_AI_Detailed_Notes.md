# Experiment 1 — Comparative Analysis of Cloud AI and Edge AI

Latency, data transfer, inference and network sensitivity

**Course:** Embedded AI and Edge Computing | **Mode:** Google Colab, CPU only | **Duration:** 2 hours

### How to execute (no hardware, no Drive mounting required)
1. Open https://colab.research.google.com/.
2. Choose File → Upload notebook and select this .ipynb, or choose File → Open notebook and use Google Drive / GitHub.
3. If needed, choose Runtime → Change runtime type, select Python 3 and no hardware accelerator (CPU).
4. Click Connect; use Shift+Enter to run the selected cell and advance. Run cells from top to bottom, or use Runtime → Run all.
5. Read the text above each code cell first; inspect its output and then the line-by-line explanation. Never skip the imports or training cells.
6. The final cell writes CSV files under the runtime's files directory. Download them from the Files pane before disconnecting; they are not automatically written to Drive.
7. Use File → Save a copy in Drive for your personal submission; rerun all cells if the runtime restarts.

All computed architecture/device numbers are simulations, not measurements of physical devices. Use a standard Colab CPU runtime; a GPU, board, account tokens, API keys or external dataset upload are not required.

## Aim and learning outcomes
Simulate the **same trained classifier** in two deployment architectures and evaluate latency, communication volume, required network data rate, deadline success and loss of connectivity. After this lab, explain how the location of inference changes end-to-end response time and how a large upstream payload can dominate transmission time.

### Background
Imagine a factory machine with sensors. A sensor window is summarized into four features: standardized temperature, vibration, current and pressure. A classifier predicts normal (0) or fault (1). In the cloud architecture, a raw sensor window is transmitted and summarized remotely. In the edge architecture, summarization and inference happen locally, then a compact result can be sent asynchronously.

**Architecture:** 

```text
Cloud: sensor → raw window → WAN upload → preprocessing → queue → classifier → WAN reply → action
Edge:  sensor → local preprocessing → local queue → classifier → action
                                         └─ compact result → optional asynchronous cloud logging
```

**Key definitions**
- Inference means using a trained model to obtain a prediction; training adjusts the model coefficients. Both architectures use the same model here to isolate architecture effects.
- Latency is the elapsed time from a ready sensor window to its decision. Throughput is completed requests per unit time; this lab measures communication demand and deadline success rather than service capacity.
- Bandwidth here is an assumed link capacity (decimal Mb/s). Required data rate is outgoing bits per second at a specified sampling rate. One byte = eight bits; 1 KiB = 1024 bytes.
- Transmission time in ms = payload bytes × 8 ÷ (rate in Mb/s × 1000). Propagation time is modeled separately from serialization time; upload and reply each have one-way propagation.
- Cloud latency = upload serialization + uplink propagation + remote preprocessing + cloud queue + cloud inference + downlink serialization + downlink propagation. Edge latency = local preprocessing + local queue + local inference. The optional edge log is asynchronous and does not delay the decision.
- The p95 latency is the 95th percentile of sampled response times. A 100 ms deadline success is the fraction of requests whose latency is at most 100 ms.

**Example:** For a 65,536-byte raw window sent at 5 Mb/s, transmission alone is 65,536 × 8 ÷ 5,000 = 104.8576 ms. A 64-byte result at the same rate requires 0.1024 ms. Propagation and server time must be added for a cloud decision.

**Assumptions:** Four features directly generated here represent hypothetical raw windows; the 64 KiB payload and 64 B telemetry result are conceptual application payloads, not actual encoded arrays. Capture time, headers, retries, security, compression, packet loss and network contention are omitted. Every connected request eventually returns; offline is treated separately as unavailable, not zero or infinite plotted latency. The model is pedagogical, not a validated industrial fault detector.

## 1. Imports and reproducibility

Load common scientific libraries. No pip install should be needed in a standard Colab environment.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
from pathlib import Path
rng = np.random.default_rng(42)
```

### Line-by-line explanation

1. `import numpy as np` — Imports numerical array and random sampling tools.
2. `import pandas as pd` — Imports tables and CSV export.
3. `import matplotlib.pyplot as plt` — Imports plotting functions for figures.
4. `from sklearn.linear_model import LogisticRegression` — Imports a binary linear classifier.
5. `from sklearn.model_selection import train_test_split` — Imports a function that makes distinct training and test groups.
6. `from sklearn.metrics import accuracy_score, confusion_matrix` — Imports measures of classification quality.
7. `from pathlib import Path` — Imports portable file-system path handling.
8. `rng = np.random.default_rng(42)` — Creates a seeded generator so random data and simulations are repeatable.

## 2. Create a synthetic sensor dataset

Build 1,000 pseudo-observations. The hidden fault rule combines sensor signals plus noise, making the learning task nontrivial but reproducible.

```python
X = rng.normal(0, 1, size=(1000, 4))
weights = np.array([1.2, 2.0, 0.8, -0.7])
noise = rng.normal(0, 0.6, size=len(X))
score = X @ weights + noise
y = (score > 0).astype(int)
features = ["temperature", "vibration", "current", "pressure"]
data = pd.DataFrame(X, columns=features)
data["fault"] = y
print(data.head().round(3))
print("Class counts:", data["fault"].value_counts().to_dict())
```

### Line-by-line explanation

1. `X = rng.normal(0, 1, size=(1000, 4))` — Creates 1,000 rows with four standardized synthetic features.
2. `weights = np.array([1.2, 2.0, 0.8, -0.7])` — Defines each feature's assumed contribution to fault risk.
3. `noise = rng.normal(0, 0.6, size=len(X))` — Adds noise so similar observations may have different labels.
4. `score = X @ weights + noise` — Computes a weighted sum plus noise for each observation.
5. `y = (score > 0).astype(int)` — Converts positive scores to fault 1 and other scores to normal 0.
6. `features = ["temperature", "vibration", "current", "pressure"]` — Names the four columns; values are standardized, not physical units.
7. `data = pd.DataFrame(X, columns=features)` — Wraps the numerical features in a labeled table.
8. `data["fault"] = y` — Adds the target class column.
9. `print(data.head().round(3))` — Displays the first five rows for inspection.
10. `print("Class counts:", data["fault"].value_counts().to_dict())` — Checks how many rows are in each class.

## 3. Train and test one model

A stratified holdout split preserves the approximate class mix. Logistic regression models a binary class; the sigmoid maps the linear score to a probability. The two architectures use identical predictions, so no accuracy difference is artificially attributed to deployment location.

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = LogisticRegression(max_iter=500, random_state=42)
model.fit(X_train, y_train)
edge_prediction = model.predict(X_test)
cloud_prediction = model.predict(X_test)
assert np.array_equal(edge_prediction, cloud_prediction)
accuracy = accuracy_score(y_test, edge_prediction)
print(f"Test accuracy: {accuracy:.2%}")
print("Confusion matrix [normal, fault]:")
print(confusion_matrix(y_test, edge_prediction, labels=[0, 1]))
```

### Line-by-line explanation

1. `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)` — Reserves 20% for testing without using those labels to fit the model.
2. `model = LogisticRegression(max_iter=500, random_state=42)` — Constructs the classifier and allows enough optimizer iterations.
3. `model.fit(X_train, y_train)` — Learns model coefficients from the training subset.
4. `edge_prediction = model.predict(X_test)` — Represents edge inference on the held-out feature vectors.
5. `cloud_prediction = model.predict(X_test)` — Represents cloud inference on the same vectors with the same trained model.
6. `assert np.array_equal(edge_prediction, cloud_prediction)` — Verifies that moving the identical model has not changed its output.
7. `accuracy = accuracy_score(y_test, edge_prediction)` — Calculates the fraction of test labels predicted correctly.
8. `print(f"Test accuracy: {accuracy:.2%}")` — Prints the held-out classification result as a percentage.
9. `print("Confusion matrix [normal, fault]:")` — Labels the following diagnostic matrix.
10. `print(confusion_matrix(y_test, edge_prediction, labels=[0, 1]))` — Rows are actual classes and columns are predicted classes.

## 4. Configure simulated architecture and network

Three connected scenarios and a separate offline case are considered. Parameters are illustrative teaching constants, not specifications of any actual network, device or cloud provider.

```python
N = 200
raw_bytes = 64 * 1024
result_bytes = 64
sample_rate_hz = 10
deadline_ms = 100
edge_pre_ms, edge_infer_ms = 12.0, 8.0
cloud_pre_ms, cloud_infer_ms = 4.0, 2.0
profiles = pd.DataFrame({"network": ["Fast", "Moderate", "Weak"], "up_mbps": [30, 5, 0.5], "down_mbps": [60, 10, 1], "prop_ms": [8, 25, 65], "jitter_ms": [2, 5, 15]})
print(profiles.to_string(index=False))
```

### Line-by-line explanation

1. `N = 200` — Simulates one latency draw for each of the 200 held-out observations.
2. `raw_bytes = 64 * 1024` — Assumes a 64 KiB raw data window goes to the cloud.
3. `result_bytes = 64` — Assumes a 64-byte compact decision or telemetry payload.
4. `sample_rate_hz = 10` — Assumes a new sensor window ten times per second for data-rate computation.
5. `deadline_ms = 100` — Sets the decision deadline used for comparison.
6. `edge_pre_ms, edge_infer_ms = 12.0, 8.0` — Assumes edge preprocessing and inference service times in milliseconds.
7. `cloud_pre_ms, cloud_infer_ms = 4.0, 2.0` — Assumes faster cloud preprocessing and inference service times.
8. `profiles = pd.DataFrame({"network": ["Fast", "Moderate", "Weak"], "up_mbps": [30, 5, 0.5], "down_mbps": [60, 10, 1], "prop_ms": [8, 25, 65], "jitter_ms": [2, 5, 15]})` — Defines upload/download capacity, one-way propagation mean and jitter standard deviation for each scenario.
9. `print(profiles.to_string(index=False))` — Displays the input assumptions before calculating anything.

## 5. Compute component-wise latency and simulation

The simulation uses arithmetic instead of delay sleeps. Each one-way propagation sample uses a normal distribution clipped to zero; queue delays are exponential with assumed means. The same edge latency draws are reused across network scenarios because local inference does not depend on WAN bandwidth.

```python
def transfer_ms(byte_count, mbps):
    return byte_count * 8 / (mbps * 1000)
edge_queue = rng.exponential(1.0, size=N)
edge_latency = edge_pre_ms + edge_queue + edge_infer_ms
records = []
for p in profiles.itertuples(index=False):
    upload = transfer_ms(raw_bytes, p.up_mbps)
    download = transfer_ms(result_bytes, p.down_mbps)
    propagation_up = np.maximum(0, rng.normal(p.prop_ms, p.jitter_ms, N))
    propagation_down = np.maximum(0, rng.normal(p.prop_ms, p.jitter_ms, N))
    cloud_queue = rng.exponential(3.0, size=N)
    cloud_latency = upload + propagation_up + cloud_pre_ms + cloud_queue + cloud_infer_ms + download + propagation_down
    for architecture, latency, outbound_bytes in [("Cloud", cloud_latency, raw_bytes), ("Edge", edge_latency, result_bytes)]:
        for i, value in enumerate(latency):
            records.append({"network": p.network, "architecture": architecture, "request": i, "latency_ms": value, "outbound_bytes": outbound_bytes, "deadline_met": value <= deadline_ms})
df = pd.DataFrame(records)
assert len(df) == 3 * 2 * N and (df.latency_ms >= 0).all()
print(df.head().round(3))
```

### Line-by-line explanation

1. `def transfer_ms(byte_count, mbps):` — Defines a reusable conversion from payload and link capacity to serialization latency.
2. `return byte_count * 8 / (mbps * 1000)` — Converts bytes to bits and decimal Mb/s to bits/ms.
3. `edge_queue = rng.exponential(1.0, size=N)` — Samples an illustrative nonnegative edge queue with 1 ms mean.
4. `edge_latency = edge_pre_ms + edge_queue + edge_infer_ms` — Computes local decision latency per request.
5. `records = []` — Starts a list that will collect every simulated request.
6. `for p in profiles.itertuples(index=False):` — Iterates through one network profile at a time.
7. `upload = transfer_ms(raw_bytes, p.up_mbps)` — Computes raw sensor-window upload serialization time.
8. `download = transfer_ms(result_bytes, p.down_mbps)` — Computes cloud result serialization time.
9. `propagation_up = np.maximum(0, rng.normal(p.prop_ms, p.jitter_ms, N))` — Generates nonnegative one-way uplink delays.
10. `propagation_down = np.maximum(0, rng.normal(p.prop_ms, p.jitter_ms, N))` — Generates independent nonnegative downlink delays.
11. `cloud_queue = rng.exponential(3.0, size=N)` — Samples a cloud queue with assumed 3 ms mean.
12. `cloud_latency = upload + propagation_up + cloud_pre_ms + cloud_queue + cloud_infer_ms + download + propagation_down` — Sums all components of cloud decision latency.
13. `for architecture, latency, outbound_bytes in [("Cloud", cloud_latency, raw_bytes), ("Edge", edge_latency, result_bytes)]:` — Evaluates cloud and edge against the same network scenario.
14. `for i, value in enumerate(latency):` — Visits each simulated decision and assigns an ID.
15. `records.append({"network": p.network, "architecture": architecture, "request": i, "latency_ms": value, "outbound_bytes": outbound_bytes, "deadline_met": value <= deadline_ms})` — Saves architecture, latency, bytes and whether the deadline was met.
16. `df = pd.DataFrame(records)` — Converts collected dictionaries to a tidy results table.
17. `assert len(df) == 3 * 2 * N and (df.latency_ms >= 0).all()` — Checks the expected row count and physical nonnegativity.
18. `print(df.head().round(3))` — Inspects raw simulated records.

## 6. Compare metrics

Aggregate by network and deployment. Required link traffic is application-payload demand; it need not be sustainable if capacity is smaller. The queue model does not respond to that overload, so deadline percentages remain illustrative.

```python
summary = df.groupby(["network", "architecture"], sort=False).agg(mean_ms=("latency_ms", "mean"), median_ms=("latency_ms", "median"), p95_ms=("latency_ms", lambda x: np.percentile(x, 95)), deadline_fraction=("deadline_met", "mean"), up_bytes=("outbound_bytes", "first")).reset_index()
summary["deadline_pct"] = 100 * summary.pop("deadline_fraction")
summary["required_up_mbps"] = summary["up_bytes"] * sample_rate_hz * 8 / 1e6
summary = summary.merge(profiles[["network", "up_mbps"]], on="network")
summary["uplink_overload"] = summary["required_up_mbps"] > summary["up_mbps"]
print(summary.round(3).to_string(index=False))
reduction = (1 - result_bytes / raw_bytes) * 100
print(f"Upstream data reduction per request: {reduction:.2f}%")
```

### Line-by-line explanation

1. `summary = df.groupby(["network", "architecture"], sort=False).agg(mean_ms=("latency_ms", "mean"), median_ms=("latency_ms", "median"), p95_ms=("latency_ms", lambda x: np.percentile(x, 95)), deadline_fraction=("deadline_met", "mean"), up_bytes=("outbound_bytes", "first")).reset_index()` — Calculates mean, median, tail latency, deadline fraction and bytes per request for each group.
2. `summary["deadline_pct"] = 100 * summary.pop("deadline_fraction")` — Converts fraction to percentage for reporting.
3. `summary["required_up_mbps"] = summary["up_bytes"] * sample_rate_hz * 8 / 1e6` — Calculates required outgoing application data rate at ten windows per second.
4. `summary = summary.merge(profiles[["network", "up_mbps"]], on="network")` — Adds each network's available uplink capacity.
5. `summary["uplink_overload"] = summary["required_up_mbps"] > summary["up_mbps"]` — Flags scenarios where average offered data exceeds assumed capacity.
6. `print(summary.round(3).to_string(index=False))` — Shows the comparison table with units in column names.
7. `reduction = (1 - result_bytes / raw_bytes) * 100` — Calculates the percentage reduction in upstream bytes for edge logging.
8. `print(f"Upstream data reduction per request: {reduction:.2f}%")` — Displays the effect of sending just the result.

## 7. Plot comparative latency, tail and bandwidth

Charts allow students to interpret the result visually. Bars are simulation outputs, not real hardware/network benchmarks.

```python
order = profiles["network"].tolist()
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
metrics = [("mean_ms", "Mean latency (ms)"), ("p95_ms", "95th percentile (ms)"), ("required_up_mbps", "Required uplink (Mb/s)")]
for ax, (column, label) in zip(axes, metrics):
    pivot = summary.pivot(index="network", columns="architecture", values=column).reindex(order)
    pivot.plot(kind="bar", ax=ax, color=["#2863A0", "#1AAE91"], rot=0)
    ax.set_ylabel(label)
    ax.set_xlabel("Network scenario")
    if column != "required_up_mbps":
        ax.axhline(deadline_ms, color="crimson", linestyle="--", label="Deadline")
        ax.legend()
plt.tight_layout()
plt.show()
```

### Line-by-line explanation

1. `order = profiles["network"].tolist()` — Preserves fast, moderate and weak scenario order.
2. `fig, axes = plt.subplots(1, 3, figsize=(16, 4))` — Creates three side-by-side plotting areas.
3. `metrics = [("mean_ms", "Mean latency (ms)"), ("p95_ms", "95th percentile (ms)"), ("required_up_mbps", "Required uplink (Mb/s)")]` — Pairs result columns with human-readable axis labels.
4. `for ax, (column, label) in zip(axes, metrics):` — Loops over each chart and corresponding metric.
5. `pivot = summary.pivot(index="network", columns="architecture", values=column).reindex(order)` — Reorganizes the result into paired architecture bars for each network.
6. `pivot.plot(kind="bar", ax=ax, color=["#2863A0", "#1AAE91"], rot=0)` — Draws the bars in two contrasting colors.
7. `ax.set_ylabel(label)` — Assigns the appropriate unit and metric.
8. `ax.set_xlabel("Network scenario")` — Labels the category axis.
9. `if column != "required_up_mbps":` — Adds a latency requirement only where the metric uses milliseconds.
10. `ax.axhline(deadline_ms, color="crimson", linestyle="--", label="Deadline")` — Shows the 100 ms deadline as a dashed reference line.
11. `ax.legend()` — Includes the deadline and architecture labels in the legend.
12. `plt.tight_layout()` — Adjusts spacing to prevent labels from overlapping.
13. `plt.show()` — Renders all three charts.

## 8. Sensitivity to payload size and link rate

Use mean assumed propagation (25 ms in each direction), fixed cloud queue mean (3 ms) and different raw payload sizes. No random jitter in this analytical sweep.

```python
rates = np.logspace(-1, 2, 100)
for size_kib in [1, 16, 64, 256]:
    delay = transfer_ms(size_kib * 1024, rates) + 2 * 25 + cloud_pre_ms + cloud_infer_ms + 3 + transfer_ms(result_bytes, 10)
    plt.plot(rates, delay, label=f"{size_kib} KiB")
plt.axhline(edge_latency.mean(), color="green", linestyle="--", label="Mean simulated edge")
plt.axhline(deadline_ms, color="crimson", linestyle=":", label="100 ms deadline")
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Upload capacity (Mb/s)")
plt.ylabel("Modeled mean latency (ms)")
plt.legend()
plt.tight_layout()
plt.show()
```

### Line-by-line explanation

1. `rates = np.logspace(-1, 2, 100)` — Creates a logarithmically spaced 0.1–100 Mb/s sweep.
2. `for size_kib in [1, 16, 64, 256]:` — Evaluates four hypothetical raw window sizes.
3. `delay = transfer_ms(size_kib * 1024, rates) + 2 * 25 + cloud_pre_ms + cloud_infer_ms + 3 + transfer_ms(result_bytes, 10)` — Computes mean analytical cloud latency at each link rate using fixed downlink 10 Mb/s.
4. `plt.plot(rates, delay, label=f"{size_kib} KiB")` — Draws a separate latency curve for each dataset size.
5. `plt.axhline(edge_latency.mean(), color="green", linestyle="--", label="Mean simulated edge")` — Adds a reference line for local decision latency.
6. `plt.axhline(deadline_ms, color="crimson", linestyle=":", label="100 ms deadline")` — Adds the desired response deadline.
7. `plt.xscale("log")` — Displays upload capacity on a logarithmic scale.
8. `plt.yscale("log")` — Displays the wide range of latencies on a logarithmic scale.
9. `plt.xlabel("Upload capacity (Mb/s)")` — Labels the horizontal axis.
10. `plt.ylabel("Modeled mean latency (ms)")` — Labels the vertical axis in milliseconds.
11. `plt.legend()` — Identifies each payload-size curve and reference line.
12. `plt.tight_layout()` — Makes axis labels fit.
13. `plt.show()` — Displays the sensitivity analysis.

## 9. Offline test and export

Offline cloud decisions are unavailable (NaN), rather than incorrectly treated as zero latency. Edge still produces local decisions; no asynchronous logs are transmitted during the outage. A possible later upload of buffered logs is outside this model.

```python
offline = pd.DataFrame({"architecture": ["Cloud", "Edge"], "decision_available": [False, True], "latency_ms": [np.nan, edge_latency.mean()], "deadline_pct": [0.0, 100 * (edge_latency <= deadline_ms).mean()], "actual_upstream_bytes": [0, 0]})
print(offline.round(3).to_string(index=False))
out = Path("exp01_results")
out.mkdir(exist_ok=True)
df.to_csv(out / "request_latency.csv", index=False)
summary.to_csv(out / "summary.csv", index=False)
offline.to_csv(out / "offline.csv", index=False)
print("Saved:", list(out.glob("*.csv")))
```

### Line-by-line explanation

1. `offline = pd.DataFrame({"architecture": ["Cloud", "Edge"], "decision_available": [False, True], "latency_ms": [np.nan, edge_latency.mean()], "deadline_pct": [0.0, 100 * (edge_latency <= deadline_ms).mean()], "actual_upstream_bytes": [0, 0]})` — Represents a disconnected network while keeping edge decisions local.
2. `print(offline.round(3).to_string(index=False))` — Displays availability and conditional latency; no cloud result means NaN.
3. `out = Path("exp01_results")` — Names a local runtime output directory.
4. `out.mkdir(exist_ok=True)` — Creates it safely even if it already exists.
5. `df.to_csv(out / "request_latency.csv", index=False)` — Exports every simulated latency sample.
6. `summary.to_csv(out / "summary.csv", index=False)` — Exports group-level performance comparisons.
7. `offline.to_csv(out / "offline.csv", index=False)` — Exports the separately modeled offline case.
8. `print("Saved:", list(out.glob("*.csv")))` — Lists the generated downloadable CSV files.

## Observations, results and discussion
- Classification accuracy is computed from the held-out synthetic examples and should match for Cloud and Edge. This does **not** prove genuine fault-detection accuracy on equipment.
- Given the selected constants, edge decisions are roughly 21 ms mean and do not depend on the WAN. Cloud latency grows when capacity falls, because raw windows must be serialized and transmitted. Under the modeled Fast case, cloud may meet the deadline; use your actual summary to check the Moderate and Weak cases.
- The upstream reduction is (1 − 64/65,536) × 100 ≈ **99.90%** under the assumed payloads. Cloud offers 5.24288 Mb/s at 10 windows/s, whereas Edge offers 0.00512 Mb/s. The Moderate and Weak cloud profiles are overloaded by this definition, so their latency calculations are optimistic; a real queue could grow.
- Edge is not always superior; if its preprocessing/inference is slow, or a small payload and fast link permit expensive cloud computation, cloud may provide shorter service time. Offline decisions need a local model and local resources.
- No runtime network packets were sent to measure latency, and no device-specific inference timings were measured.

### Student tasks
1. Change the raw payload to 1 KiB and rerun from Cell 4. Record the new summary. What changed?
2. Double edge inference from 8 to 16 ms. Determine how p95 and deadline success change.
3. Set sample_rate_hz to 50 and rerun. Does traffic demand multiply? Do simulated latency values reflect queue growth? Explain why not.
4. Compute cloud break-even upload rate analytically if its non-upload latency is less than the edge latency. If non-upload latency is already larger, explain why no positive rate can make it faster.
5. Submit screenshots of the comparison and sensitivity plots, summary CSV, and 5–8 sentences interpreting the results.

### Viva voce (questions and answers)
1. **What is inference?** Applying a trained model to new input.
2. **Why use the same model?** To isolate architecture effects from differences in prediction accuracy.
3. **Propagation versus serialization?** Propagation is travel time; serialization is the time to place all bits onto a link.
4. **What is p95 latency?** A percentile such that about 95% of observed latency values are at or below it.
5. **Why can edge inference work offline?** The model and decision computation are local.
6. **Is the bandwidth saving measured?** No, it is calculated from assumed payload sizes.
7. **Why is a deadline missed if average latency is low?** Tail delays may exceed the deadline; average hides extremes.
8. **What is excluded here?** Real networking, acquisition time, authentication, packet retransmission, resource utilization feedback, and hardware measurements.

## References (official documentation)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) — notebook location, upload, execution and runtime persistence.
- [NumPy documentation](https://numpy.org/doc/stable/) — numerical arrays, vectorized computation and random generation.
- [pandas documentation](https://pandas.pydata.org/docs/) — tabular data and CSV export.
- [Matplotlib pyplot documentation](https://matplotlib.org/stable/api/pyplot_summary.html) — charting.
- [scikit-learn accuracy_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html) — classification accuracy.

- [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)
- [train_test_split](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.train_test_split.html)
