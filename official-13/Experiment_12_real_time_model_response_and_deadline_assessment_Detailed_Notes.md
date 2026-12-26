# Experiment 12 — Real-time model response and deadline assessment

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Measure the response time of an AI model and check whether it satisfies real-time processing requirements.

## Theory and simulation assumptions
Measure host-side single-sample inference duration using perf_counter, then add explicitly simulated acquisition/queue/output delays. Response time = measured inference + assumed overhead. For a classroom deadline D=10 ms, count response times > D as deadline misses. Report median, p95 and maximum; a finite experiment with zero misses cannot prove a hard real-time guarantee.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. What is response time?
2. How does response time differ from inference latency?
3. What is a deadline miss?
4. What is p95 latency?
5. Why is a finite trace not enough for a hard real-time guarantee?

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
X,y = make_classification(n_samples=800,n_features=6,n_informative=4,n_redundant=0,random_state=7)
A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)
m = DecisionTreeClassifier(max_depth=4,random_state=7).fit(A,a)
m.predict(B[:1])
measured = []
for row in B:
    t = time.perf_counter()
    m.predict(row[None,:])
    measured.append((time.perf_counter()-t)*1000)
rng = np.random.default_rng(7)
overhead = rng.uniform(2,12,len(measured))
response = np.array(measured)+overhead
deadline = 10.0
miss = response>deadline
print('inference median ms',np.median(measured))
print('modeled response median/p95/max',np.median(response),np.percentile(response,95),max(response))
print('misses',miss.sum(),'of',len(miss),'rate',miss.mean())
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import time, numpy as np` | Import an elapsed-time clock and array utilities. |
| 2 | `from sklearn.datasets import make_classification` | Generate labelled synthetic input records. |
| 3 | `from sklearn.model_selection import train_test_split` | Isolate a test set. |
| 4 | `from sklearn.tree import DecisionTreeClassifier` | Import a small classifier. |
| 5 | `X,y = make_classification(n_samples=800,n_features=6,n_informative=4,n_redundant=0,random_state=7)` | Generate synthetic input features and labels. |
| 6 | `A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)` | Use 600 training and 200 held-out examples. |
| 7 | `m = DecisionTreeClassifier(max_depth=4,random_state=7).fit(A,a)` | Train a compact decision tree. |
| 8 | `m.predict(B[:1])` | Warm up single-record prediction before timing. |
| 9 | `measured = []` | Prepare a list for measured host inference time. |
| 10 | `for row in B:` | Process one feature vector per response. |
| 11 | `    t = time.perf_counter()` | Capture the beginning of prediction. |
| 12 | `    m.predict(row[None,:])` | Predict for one row with a batch dimension. |
| 13 | `    measured.append((time.perf_counter()-t)*1000)` | Calculate elapsed inference milliseconds. |
| 14 | `rng = np.random.default_rng(7)` | Fix seed for reproducible modeled overhead. |
| 15 | `overhead = rng.uniform(2,12,len(measured))` | Model acquisition, queue and actuator delays in milliseconds. |
| 16 | `response = np.array(measured)+overhead` | Combine measured host inference and explicitly simulated delays. |
| 17 | `deadline = 10.0` | Set the assumed real-time deadline in milliseconds. |
| 18 | `miss = response>deadline` | Identify modeled response times exceeding the deadline. |
| 19 | `print('inference median ms',np.median(measured))` | Report measured host-side inference median separately. |
| 20 | `print('modeled response median/p95/max',np.median(response),np.percentile(response,95),max(response))` | Summarize the mixed measured-and-modeled response distribution. |
| 21 | `print('misses',miss.sum(),'of',len(miss),'rate',miss.mean())` | Report deadline miss count and proportion. |

## Observation record

| Metric | Measured or modeled? | Value | Unit |
| --- | --- | --- | --- |
| Inference median | Measured host |  | ms |
| Response median | Mixed |  | ms |
| Response p95 | Mixed |  | ms |
| Response max | Mixed |  | ms |
| Deadline misses | Mixed |  | count |
| Miss rate | Mixed |  | fraction |

## Interpretation and analysis
1. Compute missed-deadline percentage and decide whether this sampled workload meets the 10 ms criterion.
2. Explain why p95, maximum and miss-rate carry different information.
3. Name at least three hardware or OS effects missing from this mixed simulation.

## Post-lab activities
1. Compare deadline values 5, 10, 15 and 20 ms using the same response trace; plot miss rate vs deadline.
2. Introduce an assumed rare 30 ms queue delay at every 20th sample and compare p95, maximum and miss rate.

## Viva practice
1. What is latency jitter?
2. Why separately report host inference and modeled overhead?
3. What is a deadline boundary condition?
4. What does a 95th percentile summarize?
5. Why is zero sampled misses not a hard real-time proof?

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