# Experiment 2 — Performance Benchmarking of AI Inference on Simulated Edge Devices

Latency, throughput, model size, memory and deployment feasibility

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
Train two small neural classifiers on the same synthetic data, implement their forward pass in NumPy, verify predictions against scikit-learn, and benchmark live Python execution on the current host. Separately simulate several edge targets with different compute rates and RAM limits; compare model accuracy, memory fit, latency, throughput and batching. There is **no connection to physical ESP32, Raspberry Pi or Jetson hardware**.

### Theory and technical notes
- A multilayer perceptron (MLP) maps an input feature vector to class scores using dense layers. Model training changes weights and biases; inference uses fixed weights. For one hidden layer, z = XW1 + b1, h = ReLU(z) = max(0,z), logits = hW2 + b2. The class is the index of the largest logit; softmax preserves that ordering.
- For input dimension d, hidden width h and c output classes, total parameters P = d×h + h + h×c + c. The dense matrix products need d×h + h×c multiply-accumulate operations (MACs) per sample, excluding bias additions, activations, comparisons and other implementation work.
- Float32 parameters occupy four bytes each when stored densely. Our modeled parameter RAM assumes all weights and biases are resident in RAM, plus batch input, hidden and logits. Activation RAM approximation = batch size × (d+h+c) × 4 bytes. Runtime scratch, allocation alignment, stack, operating system, framework metadata, and memory access cost are omitted; the estimate is **not a full device memory budget**.
- Simulated compute time in ms = batch MACs ÷ (effective MMAC/s × 1000). Add a fixed launch overhead; throughput = batch size × 1000 ÷ batch latency (samples/s). This is idealized sustained service capacity without queuing or batching wait; no actual device cycle count is claimed.
- Batch size 1 corresponds to single-sample inference; larger batches improve fixed-overhead amortization but may worsen per-batch delay, memory footprint and end-to-end waiting.
- **Host measurement:** Python's monotonic performance counter times only a NumPy forward pass plus argmax. Repeated calls after warm-up illustrate host timing variability. This does not measure embedded devices, and is not used as their simulated timing.
- **Architecture profiles:** the three profiles are fictional effective compute rates and available RAM budgets, not marketed or measured board specifications. Actual processors, optimized kernels, cache, accelerators, precision and frameworks can change performance substantially.

### Manual verification example (64 inputs, 16 hidden units, 4 classes)
P = 64×16 + 16 + 16×4 + 4 = 1108 parameters. At float32: 4432 bytes ≈ 4.33 KiB. MACs = 1024 + 64 = 1088 per sample. For one sample, activation estimate = (64+16+4)×4 = 336 bytes. Total modeled RAM = 4768 bytes ≈ 4.66 KiB. At 1 effective MMAC/s, compute time = 1.088 ms, plus the profile's fixed overhead.

### Algorithm
1. Generate labeled synthetic data; reserve a stratified test set.
2. Train two MLPs (16 and 64 hidden neurons); compare test predictions and accuracy.
3. Extract learned weights/biases as float32 arrays; implement ReLU and argmax.
4. Validate forward-pass predictions against sklearn.
5. Benchmark the forward pass on the runtime for batches 1, 8 and 32.
6. Compute modeled MACs, parameter bytes and estimated RAM for each virtual profile/batch.
7. Mark insufficient-memory combinations as infeasible, leaving their timing estimates unavailable.
8. Compare latency, throughput and size; export evidence and answer the viva.

## 1. Import dependencies

Use standard packages in a Colab CPU runtime and the built-in high resolution performance counter.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from time import perf_counter_ns
from pathlib import Path
```

### Line-by-line explanation

1. `import numpy as np` — Imports the numerical operations used in forward inference.
2. `import pandas as pd` — Imports data tables and CSV writing.
3. `import matplotlib.pyplot as plt` — Imports graphing tools.
4. `from sklearn.datasets import make_classification` — Imports a generator for labeled synthetic datasets.
5. `from sklearn.model_selection import train_test_split` — Imports a reproducible train/test splitting tool.
6. `from sklearn.neural_network import MLPClassifier` — Imports a trainable multi-layer perceptron classifier.
7. `from sklearn.metrics import accuracy_score` — Imports the fraction-correct classification metric.
8. `from time import perf_counter_ns` — Imports a monotonic high-resolution performance counter returning nanoseconds.
9. `from pathlib import Path` — Imports a platform-independent directory and filename helper.

## 2. Generate data and split

The pseudo-dataset has 64 standardized features and four classes. It is intended only for demonstrating model trade-offs; no physical sensor measurements are used.

```python
X, y = make_classification(n_samples=1600, n_features=64, n_informative=24, n_redundant=8, n_classes=4, n_clusters_per_class=1, class_sep=1.5, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
mu = X_train.mean(axis=0)
sigma = X_train.std(axis=0)
sigma = np.where(sigma == 0, 1, sigma)
X_train = ((X_train - mu) / sigma).astype(np.float32)
X_test = ((X_test - mu) / sigma).astype(np.float32)
print("Train:", X_train.shape, "Test:", X_test.shape)
print("Labels:", np.unique(y))
```

### Line-by-line explanation

1. `X, y = make_classification(n_samples=1600, n_features=64, n_informative=24, n_redundant=8, n_classes=4, n_clusters_per_class=1, class_sep=1.5, random_state=42)` — Produces 1,600 synthetic observations with four class labels; the seed makes them reproducible.
2. `X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)` — Reserves 400 unseen examples while maintaining class proportions.
3. `mu = X_train.mean(axis=0)` — Calculates per-feature means using only the training observations.
4. `sigma = X_train.std(axis=0)` — Calculates per-feature spread without test leakage.
5. `sigma = np.where(sigma == 0, 1, sigma)` — Prevents division by zero if any training feature has no variance.
6. `X_train = ((X_train - mu) / sigma).astype(np.float32)` — Standardizes training features and uses 32-bit floats.
7. `X_test = ((X_test - mu) / sigma).astype(np.float32)` — Applies the same training-fitted transformation to the test set.
8. `print("Train:", X_train.shape, "Test:", X_test.shape)` — Shows input matrix dimensions for verification.
9. `print("Labels:", np.unique(y))` — Confirms the four class indexes.

## 3. Train lightweight and wider MLPs

Both classifiers receive the same training set and hyperparameter scheme except hidden width. Training occurs once; it is not included in inference timing.

```python
models = {}
accuracy_rows = []
for name, hidden in [("Tiny-16", 16), ("Wide-64", 64)]:
    model = MLPClassifier(hidden_layer_sizes=(hidden,), activation="relu", solver="adam", max_iter=600, early_stopping=True, random_state=42)
    model.fit(X_train, y_train)
    W1, W2 = [w.astype(np.float32) for w in model.coefs_]
    b1, b2 = [b.astype(np.float32) for b in model.intercepts_]
    models[name] = (W1, b1, W2, b2)
    sklearn_pred = model.predict(X_test)
    acc = accuracy_score(y_test, sklearn_pred)
    accuracy_rows.append({"model": name, "hidden": hidden, "accuracy_pct": 100 * acc, "reference_predictions": sklearn_pred})
print(pd.DataFrame(accuracy_rows).drop(columns="reference_predictions").round(3).to_string(index=False))
```

### Line-by-line explanation

1. `models = {}` — Initializes a dictionary that will store model parameters by name.
2. `accuracy_rows = []` — Initializes a list to collect model comparison metrics.
3. `for name, hidden in [("Tiny-16", 16), ("Wide-64", 64)]:` — Trains a 16-neuron and a 64-neuron hidden layer.
4. `model = MLPClassifier(hidden_layer_sizes=(hidden,), activation="relu", solver="adam", max_iter=600, early_stopping=True, random_state=42)` — Constructs a dense neural classifier with early stopping using a training-derived validation split.
5. `model.fit(X_train, y_train)` — Learns the weights from the training observations.
6. `W1, W2 = [w.astype(np.float32) for w in model.coefs_]` — Extracts input-to-hidden and hidden-to-output weight matrices.
7. `b1, b2 = [b.astype(np.float32) for b in model.intercepts_]` — Extracts both bias arrays in float32.
8. `models[name] = (W1, b1, W2, b2)` — Stores the arrays needed for inference, without the trainer.
9. `sklearn_pred = model.predict(X_test)` — Computes the library classifier's predictions for reference.
10. `acc = accuracy_score(y_test, sklearn_pred)` — Measures held-out classification quality.
11. `accuracy_rows.append({"model": name, "hidden": hidden, "accuracy_pct": 100 * acc, "reference_predictions": sklearn_pred})` — Records model name, hidden width, accuracy and reference output for checks.
12. `print(pd.DataFrame(accuracy_rows).drop(columns="reference_predictions").round(3).to_string(index=False))` — Displays the test accuracy without printing all 400 predictions.

## 4. Implement and validate the neural network forward pass

The model's class labels are 0–3 in this generated dataset. For any other label encoding, map argmax indexes back to the classifier's class labels.

```python
def predict_numpy(batch, params):
    W1, b1, W2, b2 = params
    hidden = np.maximum(batch @ W1 + b1, 0)
    logits = hidden @ W2 + b2
    return np.argmax(logits, axis=1)
for row in accuracy_rows:
    name = row["model"]
    predicted = predict_numpy(X_test, models[name])
    agreement = (predicted == row["reference_predictions"]).mean()
    print(f"{name}: implementation agreement = {agreement:.2%}")
    assert agreement >= 0.99
```

### Line-by-line explanation

1. `def predict_numpy(batch, params):` — Defines a function that accepts a two-dimensional input batch and fixed model arrays.
2. `W1, b1, W2, b2 = params` — Unpacks the two dense weight matrices and two bias vectors.
3. `hidden = np.maximum(batch @ W1 + b1, 0)` — Computes the first matrix product, adds bias and applies ReLU.
4. `logits = hidden @ W2 + b2` — Computes the unnormalized score for every class.
5. `return np.argmax(logits, axis=1)` — Returns the index of the largest class score for each row.
6. `for row in accuracy_rows:` — Visits each model's saved reference output.
7. `name = row["model"]` — Retrieves the model's key.
8. `predicted = predict_numpy(X_test, models[name])` — Runs the independent NumPy implementation over the held-out set.
9. `agreement = (predicted == row["reference_predictions"]).mean()` — Calculates how often the NumPy and scikit-learn predictions agree.
10. `print(f"{name}: implementation agreement = {agreement:.2%}")` — Shows the implementation consistency check.
11. `assert agreement >= 0.99` — Allows minor float32 rounding differences while rejecting materially incorrect implementations.

## 5. Calculate model footprint and MAC counts

Use actual NumPy array sizes for parameter storage rather than guessing. This is parameter bytes, not a serialized model file or whole-process RAM.

```python
stats = []
for row in accuracy_rows:
    name = row["model"]
    W1, b1, W2, b2 = models[name]
    d, h = W1.shape
    classes = W2.shape[1]
    param_count = sum(arr.size for arr in (W1, b1, W2, b2))
    param_bytes = sum(arr.nbytes for arr in (W1, b1, W2, b2))
    macs = d * h + h * classes
    assert param_count == d*h + h + h*classes + classes and param_bytes == 4*param_count
    stats.append({"model": name, "d": d, "h": h, "classes": classes, "params": param_count, "param_bytes": param_bytes, "macs_per_sample": macs, "accuracy_pct": row["accuracy_pct"]})
model_stats = pd.DataFrame(stats)
print(model_stats.round(3).to_string(index=False))
```

### Line-by-line explanation

1. `stats = []` — Collects one set of static resource metrics for each model.
2. `for row in accuracy_rows:` — Iterates over the two trained models.
3. `name = row["model"]` — Reads the model name.
4. `W1, b1, W2, b2 = models[name]` — Unpacks weights and biases.
5. `d, h = W1.shape` — Reads the input feature count and hidden width.
6. `classes = W2.shape[1]` — Reads the number of output classes.
7. `param_count = sum(arr.size for arr in (W1, b1, W2, b2))` — Counts scalars across the four parameter arrays.
8. `param_bytes = sum(arr.nbytes for arr in (W1, b1, W2, b2))` — Sums their actual NumPy element storage bytes.
9. `macs = d * h + h * classes` — Counts dense-layer multiply-accumulates per forward sample.
10. `assert param_count == d*h + h + h*classes + classes and param_bytes == 4*param_count` — Confirms the parameter formula and float32 assumption.
11. `stats.append({"model": name, "d": d, "h": h, "classes": classes, "params": param_count, "param_bytes": param_bytes, "macs_per_sample": macs, "accuracy_pct": row["accuracy_pct"]})` — Stores resource metrics together with observed held-out accuracy.
12. `model_stats = pd.DataFrame(stats)` — Builds a compact comparison table.
13. `print(model_stats.round(3).to_string(index=False))` — Displays actual model shapes, bytes, MAC counts and accuracy.

## 6. Measure inference on the current Python runtime

Measure 200 repeated calls after 30 warm-up iterations for each model/batch. Host numbers can vary based on software, CPU/GPU backend and other tasks. No waiting, model training, data preparation or file writing occurs inside the timed region; allocation and argmax do occur there.

```python
batch_sizes = [1, 8, 32]
host_rows = []
for name, params in models.items():
    for batch_size in batch_sizes:
        batch = X_test[:batch_size].copy()
        for _ in range(30):
            predict_numpy(batch, params)
        durations = []
        for _ in range(200):
            start = perf_counter_ns()
            predict_numpy(batch, params)
            durations.append((perf_counter_ns() - start) / 1e6)
        mean_ms = np.mean(durations)
        host_rows.append({"model": name, "batch": batch_size, "mean_ms": mean_ms, "p50_ms": np.median(durations), "p95_ms": np.percentile(durations, 95), "samples_per_s": batch_size * 1000 / mean_ms})
host = pd.DataFrame(host_rows)
print("MEASURED ON CURRENT PYTHON HOST ONLY")
print(host.round(5).to_string(index=False))
```

### Line-by-line explanation

1. `batch_sizes = [1, 8, 32]` — Selects three workloads for testing batch-size impact.
2. `host_rows = []` — Prepares a table of measured host timings.
3. `for name, params in models.items():` — Benchmarks both models.
4. `for batch_size in batch_sizes:` — Tests one batch size at a time.
5. `batch = X_test[:batch_size].copy()` — Selects a fixed contiguous test batch outside the timed region.
6. `for _ in range(30):` — Performs 30 warm-up calls before recording timings.
7. `predict_numpy(batch, params)` — Warms the code path and numerical backend.
8. `durations = []` — Prepares a list of individual call durations.
9. `for _ in range(200):` — Repeats the inference 200 times.
10. `start = perf_counter_ns()` — Captures the clock immediately before inference.
11. `predict_numpy(batch, params)` — Runs the same forward inference as in the validation stage.
12. `durations.append((perf_counter_ns() - start) / 1e6)` — Captures elapsed time and converts nanoseconds to milliseconds.
13. `mean_ms = np.mean(durations)` — Calculates the mean measured batch time.
14. `host_rows.append({"model": name, "batch": batch_size, "mean_ms": mean_ms, "p50_ms": np.median(durations), "p95_ms": np.percentile(durations, 95), "samples_per_s": batch_size * 1000 / mean_ms})` — Summarizes observed host batch latency and estimated sequential throughput from mean timing.
15. `host = pd.DataFrame(host_rows)` — Converts timing records into a DataFrame.
16. `print("MEASURED ON CURRENT PYTHON HOST ONLY")` — Explicitly distinguishes host measurements from virtual device estimates.
17. `print(host.round(5).to_string(index=False))` — Prints useful precision for potentially short execution times.

## 7. Define virtual edge-device profiles

These hypothetical settings intentionally let students explore a tight memory limit and two faster targets. They are simplistic effective MAC throughput assumptions, not clock frequencies or real processor specifications.

```python
devices = pd.DataFrame({"device": ["Virtual MCU", "Virtual Edge CPU", "Virtual Accelerator"], "effective_mmac_s": [1.0, 50.0, 500.0], "available_ram_kib": [12.0, 128.0, 1024.0], "fixed_overhead_ms": [0.5, 0.2, 0.8]})
latency_target_ms = 10
print(devices.to_string(index=False))
```

### Line-by-line explanation

1. `devices = pd.DataFrame({"device": ["Virtual MCU", "Virtual Edge CPU", "Virtual Accelerator"], "effective_mmac_s": [1.0, 50.0, 500.0], "available_ram_kib": [12.0, 128.0, 1024.0], "fixed_overhead_ms": [0.5, 0.2, 0.8]})` — Creates three fictional target profiles with compute throughput, memory budget and fixed dispatch overhead.
2. `latency_target_ms = 10` — Sets an illustrative per-batch latency goal.
3. `print(devices.to_string(index=False))` — Displays all independent simulation input assumptions.

## 8. Simulate deployment feasibility and performance

When modeled RAM exceeds the budget, mark that configuration infeasible and do not report a hypothetical successful inference latency. The memory estimate assumes activations and weights coexist; only the explicit arrays are counted, not framework buffers.

```python
sim_rows = []
for device in devices.itertuples(index=False):
    for m in model_stats.itertuples(index=False):
        for batch in batch_sizes:
            activation_bytes = batch * (m.d + m.h + m.classes) * 4
            ram_kib = (m.param_bytes + activation_bytes) / 1024
            feasible = ram_kib <= device.available_ram_kib
            compute_ms = batch * m.macs_per_sample / (device.effective_mmac_s * 1000)
            latency = device.fixed_overhead_ms + compute_ms if feasible else np.nan
            throughput = batch * 1000 / latency if feasible else np.nan
            sim_rows.append({"device": device.device, "model": m.model, "batch": batch, "modeled_ram_kib": ram_kib, "available_ram_kib": device.available_ram_kib, "feasible": feasible, "sim_batch_ms": latency, "sim_samples_per_s": throughput, "deadline_met": bool(feasible and latency <= latency_target_ms), "accuracy_pct": m.accuracy_pct})
sim = pd.DataFrame(sim_rows)
assert len(sim) == len(devices)*len(model_stats)*len(batch_sizes)
assert sim.loc[~sim.feasible, "sim_batch_ms"].isna().all()
print(sim.round(4).to_string(index=False))
```

### Line-by-line explanation

1. `sim_rows = []` — Starts a list for all device/model/batch combinations.
2. `for device in devices.itertuples(index=False):` — Loops over each virtual profile.
3. `for m in model_stats.itertuples(index=False):` — Loops over each trained model's static resource metrics.
4. `for batch in batch_sizes:` — Evaluates three workloads per model and device.
5. `activation_bytes = batch * (m.d + m.h + m.classes) * 4` — Estimates storage for float32 input, hidden and output arrays.
6. `ram_kib = (m.param_bytes + activation_bytes) / 1024` — Calculates modeled resident array storage in KiB.
7. `feasible = ram_kib <= device.available_ram_kib` — Checks whether modeled array RAM fits the assumed available budget.
8. `compute_ms = batch * m.macs_per_sample / (device.effective_mmac_s * 1000)` — Converts required MACs and effective rate to idealized compute time in milliseconds.
9. `latency = device.fixed_overhead_ms + compute_ms if feasible else np.nan` — Calculates per-batch latency only for feasible configurations.
10. `throughput = batch * 1000 / latency if feasible else np.nan` — Calculates samples per second from batch service time.
11. `sim_rows.append({"device": device.device, "model": m.model, "batch": batch, "modeled_ram_kib": ram_kib, "available_ram_kib": device.available_ram_kib, "feasible": feasible, "sim_batch_ms": latency, "sim_samples_per_s": throughput, "deadline_met": bool(feasible and latency <= latency_target_ms), "accuracy_pct": m.accuracy_pct})` — Records the simulation outcome; unavailable timings are intentionally NaN.
12. `sim = pd.DataFrame(sim_rows)` — Builds a structured table of all 18 configurations.
13. `assert len(sim) == len(devices)*len(model_stats)*len(batch_sizes)` — Verifies that every combination was tested.
14. `assert sim.loc[~sim.feasible, "sim_batch_ms"].isna().all()` — Confirms that impossible configurations have no fake latency value.
15. `print(sim.round(4).to_string(index=False))` — Displays the complete simulated comparison table.

## 9. Visualize memory, latency and throughput

Only feasible configurations receive timing bars. An absent bar is not zero latency; consult the explicit feasibility table. Use the chart of single-batch latency with the throughput chart to understand trade-offs.

```python
single = sim[sim["batch"] == 1]
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
single.pivot(index="device", columns="model", values="sim_batch_ms").plot.bar(ax=axes[0], color=["#2863A0", "#1AAE91"], rot=15)
axes[0].set_ylabel("Simulated latency (ms)")
axes[0].axhline(latency_target_ms, color="crimson", linestyle="--")
model_stats.set_index("model")["param_bytes"].div(1024).plot.bar(ax=axes[1], color=["#2863A0", "#1AAE91"], rot=0)
axes[1].set_ylabel("Parameter storage (KiB)")
for (device, name), group in sim[sim.feasible].groupby(["device", "model"]):
    group = group.sort_values("batch")
    axes[2].plot(group.batch, group.sim_samples_per_s, marker="o", label=f"{device} / {name}")
axes[2].set_xlabel("Batch size")
axes[2].set_ylabel("Simulated throughput (samples/s)")
axes[2].legend(fontsize=7)
plt.tight_layout()
plt.show()
```

### Line-by-line explanation

1. `single = sim[sim["batch"] == 1]` — Filters the simulated data to single-sample inference.
2. `fig, axes = plt.subplots(1, 3, figsize=(16, 5))` — Creates three side-by-side charts.
3. `single.pivot(index="device", columns="model", values="sim_batch_ms").plot.bar(ax=axes[0], color=["#2863A0", "#1AAE91"], rot=15)` — Draws simulated single-sample batch latency; infeasible entries have no bar.
4. `axes[0].set_ylabel("Simulated latency (ms)")` — Labels latency units.
5. `axes[0].axhline(latency_target_ms, color="crimson", linestyle="--")` — Adds the 10 ms target.
6. `model_stats.set_index("model")["param_bytes"].div(1024).plot.bar(ax=axes[1], color=["#2863A0", "#1AAE91"], rot=0)` — Compares dense float32 parameter storage in KiB.
7. `axes[1].set_ylabel("Parameter storage (KiB)")` — Labels the memory chart's unit.
8. `for (device, name), group in sim[sim.feasible].groupby(["device", "model"]):` — Selects each device and model with feasible batch sizes.
9. `group = group.sort_values("batch")` — Orders points by increasing batch size.
10. `axes[2].plot(group.batch, group.sim_samples_per_s, marker="o", label=f"{device} / {name}")` — Plots estimated sequential sample throughput versus batch size.
11. `axes[2].set_xlabel("Batch size")` — Identifies the horizontal workload variable.
12. `axes[2].set_ylabel("Simulated throughput (samples/s)")` — Specifies the vertical throughput unit.
13. `axes[2].legend(fontsize=7)` — Identifies all device/model curves.
14. `plt.tight_layout()` — Arranges plot spacing.
15. `plt.show()` — Displays the complete comparison.

## 10. Select feasible configurations and export

Filter for both memory fit and the batch deadline before ranking by accuracy and then throughput. This ranking is an illustrative selection rule, not an actual purchasing or deployment recommendation.

```python
eligible = sim[sim["feasible"] & sim["deadline_met"]].sort_values(["accuracy_pct", "sim_samples_per_s"], ascending=False)
print("Feasible combinations meeting the target:")
print(eligible.round(4).to_string(index=False))
out = Path("exp02_results")
out.mkdir(exist_ok=True)
model_stats.to_csv(out / "model_stats.csv", index=False)
host.to_csv(out / "host_timings.csv", index=False)
sim.to_csv(out / "simulated_devices.csv", index=False)
eligible.to_csv(out / "eligible_configurations.csv", index=False)
print("Saved:", list(out.glob("*.csv")))
```

### Line-by-line explanation

1. `eligible = sim[sim["feasible"] & sim["deadline_met"]].sort_values(["accuracy_pct", "sim_samples_per_s"], ascending=False)` — Finds combinations that meet both modeled resource and timing requirements, ranking them by accuracy then throughput.
2. `print("Feasible combinations meeting the target:")` — Labels the filtered output.
3. `print(eligible.round(4).to_string(index=False))` — Displays the decision table; empty means no configuration satisfies the assumptions.
4. `out = Path("exp02_results")` — Creates a runtime-local path for exported files.
5. `out.mkdir(exist_ok=True)` — Ensures the directory exists.
6. `model_stats.to_csv(out / "model_stats.csv", index=False)` — Saves measured accuracy and static resource estimates.
7. `host.to_csv(out / "host_timings.csv", index=False)` — Saves host-only timing statistics separately from simulated results.
8. `sim.to_csv(out / "simulated_devices.csv", index=False)` — Saves all virtual device configurations including infeasible ones.
9. `eligible.to_csv(out / "eligible_configurations.csv", index=False)` — Saves the configurations passing both criteria.
10. `print("Saved:", list(out.glob("*.csv")))` — Lists the CSV files students can download.

## Observations and interpretation
- Tiny-16 has 1,108 parameters and 1,088 MACs/sample; Wide-64 has 4,420 parameters and 4,352 MACs/sample. Check the table with the formula; the larger model has four times the dense MAC count.
- Width may improve learning capacity but accuracy improvement is not guaranteed. Use the measured held-out result, not a presumed ranking.
- Under a 12 KiB virtual budget, Wide-64's dense weights already exceed the budget (17.27 KiB), so it is infeasible for all tested batches. Tiny-16 fits for small batches, but at batch 32 its modeled RAM exceeds the same budget. A missing bar is not a zero-time prediction.
- Simulated throughput can improve with batching because overhead is amortized. It does not include time waiting for a batch to fill. The accelerator's larger overhead may make it slower than the virtual CPU for tiny batches, despite a higher compute rate.
- Actual host measurements are not reproducible to exact timing across sessions. The static formula and virtual profiles are reproducible for the same shapes and assumptions. None of these timings establish real hardware capability.

### Student work and lab record
1. Verify one parameter/MAC calculation by hand for Wide-64.
2. Change virtual MCU RAM to 24 KiB. Predict which configurations fit before executing, then verify.
3. Double Wide-64 hidden units by editing Cell 3; rerun all dependent cells. How do accuracy, memory and MAC count change?
4. Change the per-batch deadline to 2 ms and record the new eligible configurations. Explain the selection rule and its limitations.
5. Repeat host timing in another CPU session; explain why measurements change.
6. Submit the code notebook, charts, model_stats.csv, host_timings.csv, simulated_devices.csv, and a short recommendation based strictly on the assumptions.

### Viva questions and answers
1. **What is a MAC?** Multiplication followed by accumulation; dense layers require many such operations.
2. **Why compare p50 and p95?** Median shows a typical sample; p95 shows a tail percentile and timing variation.
3. **Why warm up before benchmarking?** Initial calls may contain initialization or cold-cache overhead, which can distort steady-use results.
4. **Why separate host and virtual device metrics?** The host is actually timed; virtual device numbers follow assumed rates and memory budgets.
5. **Why do larger batches need more memory?** Each additional sample requires input and intermediate/output activation storage.
6. **Why is an infeasible latency NaN?** The configuration cannot be considered a successful deployment within the modeled budget.
7. **Why is the test data not used to normalize training?** Using test statistics during model development could leak test information.
8. **What would a real device evaluation require?** Actual board, runtime, model format, precision, execution profiling, end-to-end timing, memory tooling and multiple representative runs.

## References (official documentation)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html) — notebook location, upload, execution and runtime persistence.
- [NumPy documentation](https://numpy.org/doc/stable/) — numerical arrays, vectorized computation and random generation.
- [pandas documentation](https://pandas.pydata.org/docs/) — tabular data and CSV export.
- [Matplotlib pyplot documentation](https://matplotlib.org/stable/api/pyplot_summary.html) — charting.
- [scikit-learn accuracy_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html) — classification accuracy.

- [MLPClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html)
- [make_classification](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.make_classification.html)
- [NumPy matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html)
- [Python performance counter](https://docs.python.org/3/library/time.html#time.perf_counter_ns)
