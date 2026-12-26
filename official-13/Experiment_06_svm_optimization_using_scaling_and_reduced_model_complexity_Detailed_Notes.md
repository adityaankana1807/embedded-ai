# Experiment 06 — SVM optimization using scaling and reduced model complexity

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Implement an SVM classification model and optimize it for edge deployment using feature scaling and reduced model complexity.

## Theory and simulation assumptions
Support vector machines separate classes using a learned margin. StandardScaler standardizes a feature with z = (x−mean)/standard deviation; use a fitted Pipeline to prevent test leakage. Compare a scaled RBF SVC and a scaled linear SVM (LinearSVC). The linear model stores weights rather than evaluating an RBF kernel against support vectors. Performance depends on data.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. What is a support vector machine?
2. What is a margin?
3. Why is feature scaling important for SVMs?
4. What is data leakage?
5. How do linear and RBF decision boundaries differ?

## Algorithm / flow
1. Prepare synthetic input or built-in data and the fixed assumptions.
2. Instantiate the model / policy or virtual sensor formula.
3. Execute the program with its original parameters.
4. Observe the console/plots, record the supplied metrics and calculate the requested quantities.
5. Modify one controlled variable in the post-lab, rerun and compare. Retain the original run.

## Full runnable Python program
```python
import numpy as np, pickle, time
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC
X,y = load_breast_cancer(return_X_y=True)
A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)
models = [('RBF',SVC(C=1,kernel='rbf')),('Linear',LinearSVC(C=.1,max_iter=10000,random_state=7))]
for name,clf in models:
    m = make_pipeline(StandardScaler(),clf)
    m.fit(A,a)
    m.predict(B)
    times = []
    for _ in range(10):
        t = time.perf_counter(); p = m.predict(B)
        times.append((time.perf_counter()-t)*1000)
    print(name,np.mean(p==b),'bytes',len(pickle.dumps(m,protocol=4)),'ms',np.median(times))
    print('support vectors' if name=='RBF' else 'linear weights',len(clf.support_) if name=='RBF' else clf.coef_.size)
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import numpy as np, pickle, time` | Import arrays, serialization and timing utilities. |
| 2 | `from sklearn.datasets import load_breast_cancer` | Load a standard built-in numeric classification dataset for educational benchmarking. |
| 3 | `from sklearn.model_selection import train_test_split` | Import train/test splitting. |
| 4 | `from sklearn.preprocessing import StandardScaler` | Import training-fitted standardization. |
| 5 | `from sklearn.pipeline import make_pipeline` | Combine scaling and classification in one model. |
| 6 | `from sklearn.svm import SVC, LinearSVC` | Import nonlinear kernel SVM and compact linear SVM. |
| 7 | `X,y = load_breast_cancer(return_X_y=True)` | Obtain feature matrix and target labels (no patient diagnosis task). |
| 8 | `A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)` | Hold out 25 percent of examples for evaluation. |
| 9 | `models = [('RBF',SVC(C=1,kernel='rbf')),('Linear',LinearSVC(C=.1,max_iter=10000,random_state=7))]` | Choose a nonlinear baseline and lower-complexity linear alternative. |
| 10 | `for name,clf in models:` | Process the two models with the same protocol. |
| 11 | `    m = make_pipeline(StandardScaler(),clf)` | Fit scaling only with the training set inside the pipeline. |
| 12 | `    m.fit(A,a)` | Learn training feature statistics and the decision function. |
| 13 | `    m.predict(B)` | Warm up the inference path. |
| 14 | `    times = []` | Collect repeated batch latencies. |
| 15 | `    for _ in range(10):` | Repeat prediction ten times. |
| 16 | `        t = time.perf_counter(); p = m.predict(B)` | Start the timer and predict the held-out features. |
| 17 | `        times.append((time.perf_counter()-t)*1000)` | Convert elapsed seconds to milliseconds. |
| 18 | `    print(name,np.mean(p==b),'bytes',len(pickle.dumps(m,protocol=4)),'ms',np.median(times))` | Print test accuracy, serialized bytes and median batch latency. |
| 19 | `    print('support vectors' if name=='RBF' else 'linear weights',len(clf.support_) if name=='RBF' else clf.coef_.size)` | Report an appropriate complexity indicator for each classifier. |

## Observation record

| Model | Accuracy | File bytes | Median batch ms | Complexity indicator |
| --- | --- | --- | --- | --- |
| Scaled RBF |  |  |  |  |
| Scaled linear |  |  |  |  |

## Interpretation and analysis
1. Compare both models on the same held-out examples.
2. Explain why scaling must be fitted on training samples only.
3. Evaluate whether a linear decision boundary is adequate for this dataset; avoid universal claims.

## Post-lab activities
1. Train an unscaled RBF SVC and compare accuracy and latency with the scaled RBF model.
2. Vary linear C over .01, .1, 1 and 10; report all metrics and justify a choice.

## Viva practice
1. What does StandardScaler learn?
2. What is RBF?
3. What is C?
4. Why use LinearSVC for a compact model?
5. What does a pipeline prevent?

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