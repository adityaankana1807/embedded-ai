# Experiment 10 — Accuracy, execution time and throughput benchmarking

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Evaluate the performance of a Machine Learning model by measuring prediction accuracy, execution time and throughput in an embedded AI application.

## Theory and simulation assumptions
Train a decision tree on generated classification data. Accuracy = correct / evaluated; batch latency = elapsed prediction seconds ×1000; throughput = number of processed predictions / elapsed seconds. Use warm-up, repeated measurements, identical test samples and a high resolution monotonic clock. Measure only host-side inference (not acquisition, preprocessing or networking).

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. Define classification accuracy.
2. Define latency and throughput with units.
3. Why isolate the test data?
4. Why warm up the model before timing?
5. How can batching change throughput?

## Algorithm / flow
1. Prepare synthetic input or built-in data and the fixed assumptions.
2. Instantiate the model / policy or virtual sensor formula.
3. Execute the program with its original parameters.
4. Observe the console/plots, record the supplied metrics and calculate the requested quantities.
5. Modify one controlled variable in the post-lab, rerun and compare. Retain the original run.

## Full runnable Python program
```python
import time, numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
X,y = make_classification(n_samples=1600,n_features=8,n_informative=5,random_state=7)
A,B,a,b = train_test_split(X,y,test_size=.25,stratify=y,random_state=7)
m = DecisionTreeClassifier(max_depth=5,random_state=7).fit(A,a)
p = m.predict(B)
print('accuracy',np.mean(p==b))
for batch in [1,16,64,400]:
    m.predict(B[:batch])
    times = []
    for _ in range(30):
        start = time.perf_counter()
        m.predict(B[:batch])
        times.append(time.perf_counter()-start)
    med = np.median(times)
    print(batch,'median ms',med*1000,'p95 ms',np.percentile(times,95)*1000,'samples/s',batch/med)
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import time, numpy as np` | Import a performance clock and numerical statistics. |
| 2 | `from sklearn.datasets import make_classification` | Import a reproducible synthetic dataset generator. |
| 3 | `from sklearn.model_selection import train_test_split` | Import the train/test split. |
| 4 | `from sklearn.tree import DecisionTreeClassifier` | Import a lightweight tree classifier. |
| 5 | `X,y = make_classification(n_samples=1600,n_features=8,n_informative=5,random_state=7)` | Make labelled synthetic eight-feature records. |
| 6 | `A,B,a,b = train_test_split(X,y,test_size=.25,stratify=y,random_state=7)` | Reserve 400 test samples. |
| 7 | `m = DecisionTreeClassifier(max_depth=5,random_state=7).fit(A,a)` | Train one compact model. |
| 8 | `p = m.predict(B)` | Predict the test set and warm the inference path. |
| 9 | `print('accuracy',np.mean(p==b))` | Compute accuracy on the complete held-out test set. |
| 10 | `for batch in [1,16,64,400]:` | Evaluate multiple prediction batch sizes. |
| 11 | `    m.predict(B[:batch])` | Warm up this specific batch shape. |
| 12 | `    times = []` | Initialize latency measurements for the current batch size. |
| 13 | `    for _ in range(30):` | Execute 30 repeated predictions of the same batch. |
| 14 | `        start = time.perf_counter()` | Capture the start reading of the clock. |
| 15 | `        m.predict(B[:batch])` | Run inference for this many test records. |
| 16 | `        times.append(time.perf_counter()-start)` | Record inference-only wall elapsed time in seconds. |
| 17 | `    med = np.median(times)` | Calculate median batch latency. |
| 18 | `    print(batch,'median ms',med*1000,'p95 ms',np.percentile(times,95)*1000,'samples/s',batch/med)` | Display median, tail latency and throughput based on median elapsed time. |

## Observation record

| Batch size | Accuracy (full test) | Median ms | p95 ms | Samples/s |
| --- | --- | --- | --- | --- |
| 1 |  |  |  |  |
| 16 |  |  |  |  |
| 64 |  |  |  |  |
| 400 |  |  |  |  |

## Interpretation and analysis
1. Verify the throughput equation using one measured row.
2. Compare single-sample latency and larger-batch throughput.
3. Explain variability and why Colab timing is not Raspberry Pi timing.

## Post-lab activities
1. Compare decision trees of maximum depth 3 and 8, using identical data and timing methodology.
2. Increase repeat count from 30 to 100; compare median and p95 and discuss measurement stability.

## Viva practice
1. What does accuracy mean?
2. What is p95?
3. Why use perf_counter?
4. What is batch inference?
5. Does throughput directly specify worst-case real-time performance?

## Troubleshooting
- **NameError:** restart the runtime and rerun the complete program cell; keep variable names and indentation intact.
- **ModuleNotFoundError:** install the missing library in a separate notebook cell and restart if asked.
- **SyntaxError/IndentationError:** copy from the original notebook, not a wrapped PDF line.
- **Unexpected results:** verify seeds, thresholds, input shapes, data units, library versions and whether a value is modeled or measured.
- Record actual outputs; do not claim physical-device performance.

## References
- Official course handout: Embedded AI and Edge Computing (24CS02HF), 2026–27 Even Semester, practical list and CO mapping, pp. 24–25.
- Google Colab FAQ: https://research.google.com/colaboratory/faq.html
- TensorFlow Lite converter: https://www.tensorflow.org/api_docs/python/tf/lite/TFLiteConverter
- Random Forest: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- SVM: https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
- StandardScaler: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- Python elapsed-time clock: https://docs.python.org/3/library/time.html#time.perf_counter