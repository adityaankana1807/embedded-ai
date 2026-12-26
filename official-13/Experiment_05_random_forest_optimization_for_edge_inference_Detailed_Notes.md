# Experiment 05 — Random Forest optimization for edge inference

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Optimize a Random Forest classifier by reducing the number of trees and limiting tree depth, thereby reducing memory requirements and prediction time.

## Theory and simulation assumptions
A Random Forest aggregates multiple decision trees. Restrict n_estimators and max_depth to reduce complexity; evaluate both models using the same train/test split. Serialized pickle size is a reproducible storage proxy, not actual memory footprint. Repeated warmed batch predictions estimate elapsed runtime on the Colab host, not a microcontroller.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. What is a decision tree?
2. How does a Random Forest aggregate trees?
3. What does max_depth control?
4. Why should both models use the same test set?
5. How do serialized size and RAM differ?

## Algorithm / flow
1. Prepare synthetic input or built-in data and the fixed assumptions.
2. Instantiate the model / policy or virtual sensor formula.
3. Execute the program with its original parameters.
4. Observe the console/plots, record the supplied metrics and calculate the requested quantities.
5. Modify one controlled variable in the post-lab, rerun and compare. Retain the original run.

## Full runnable Python program
```python
import pickle, time, numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
X,y = make_classification(n_samples=1000,n_features=8,n_informative=5,random_state=7)
A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)
configs = [('baseline',100,None),('compact',15,4)]
for name,n,depth in configs:
    m = RandomForestClassifier(n_estimators=n,max_depth=depth,random_state=7,n_jobs=1)
    m.fit(A,a)
    m.predict(B)
    times = []
    for _ in range(10):
        t = time.perf_counter()
        p = m.predict(B)
        times.append((time.perf_counter()-t)*1000)
    size = len(pickle.dumps(m,protocol=4))
    nodes = sum(t.tree_.node_count for t in m.estimators_)
    print(name,'accuracy',np.mean(p==b),'bytes',size,'nodes',nodes,'median ms',np.median(times))
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import pickle, time, numpy as np` | Load serialization, elapsed-time measurement and numeric helpers. |
| 2 | `from sklearn.datasets import make_classification` | Generate a labelled synthetic classification dataset. |
| 3 | `from sklearn.model_selection import train_test_split` | Import a helper to isolate held-out samples. |
| 4 | `from sklearn.ensemble import RandomForestClassifier` | Import the ensemble classifier. |
| 5 | `X,y = make_classification(n_samples=1000,n_features=8,n_informative=5,random_state=7)` | Create 1000 examples with eight features. |
| 6 | `A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)` | Make a stratified 75/25 split. |
| 7 | `configs = [('baseline',100,None),('compact',15,4)]` | Compare 100 unrestricted trees vs 15 trees with depth limit four. |
| 8 | `for name,n,depth in configs:` | Repeat training and measurement for each configuration. |
| 9 | `    m = RandomForestClassifier(n_estimators=n,max_depth=depth,random_state=7,n_jobs=1)` | Construct the model with explicitly controlled complexity. |
| 10 | `    m.fit(A,a)` | Train on the same training split each time. |
| 11 | `    m.predict(B)` | Warm up the prediction path outside timing. |
| 12 | `    times = []` | Store repeated batch times for a representative median. |
| 13 | `    for _ in range(10):` | Repeat whole-test-set prediction ten times. |
| 14 | `        t = time.perf_counter()` | Read the high-resolution elapsed-time clock before prediction. |
| 15 | `        p = m.predict(B)` | Predict all held-out labels. |
| 16 | `        times.append((time.perf_counter()-t)*1000)` | Record elapsed milliseconds for this batch. |
| 17 | `    size = len(pickle.dumps(m,protocol=4))` | Estimate storage by counting serialized model bytes. |
| 18 | `    nodes = sum(t.tree_.node_count for t in m.estimators_)` | Count all nodes in the constituent trees. |
| 19 | `    print(name,'accuracy',np.mean(p==b),'bytes',size,'nodes',nodes,'median ms',np.median(times))` | Report accuracy, storage proxy, model complexity and batch latency. |

## Observation record

| Model | Accuracy | Size (bytes) | Nodes | Median batch ms |
| --- | --- | --- | --- | --- |
| Baseline |  |  |  |  |
| Compact |  |  |  |  |

## Interpretation and analysis
1. Calculate percent model size reduction and batch-time speedup.
2. Discuss the accuracy versus complexity trade-off using your measured values.
3. Explain why repeat timing and warmup are necessary.

## Post-lab activities
1. Evaluate 5, 15, 30 and 100 trees at depth 4; compare accuracy, size and latency in a table.
2. Hold tree count constant at 15, vary max_depth across 2, 4, 8 and None, and select a suitable accuracy-size trade-off.

## Viva practice
1. What does n_estimators specify?
2. Why limit tree depth?
3. What is a node?
4. What is serialization?
5. Why is a desktop timing not an embedded-device benchmark?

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