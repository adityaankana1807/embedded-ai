# Experiment 13 — Lightweight machine learning for obstacle-aware navigation

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Implement a lightweight Machine Learning model for obstacle detection and intelligent navigation decisions.

## Theory and simulation assumptions
Train a shallow decision tree from synthetic forward/left/right ranges and labels from an instructor-defined policy: <15 cm STOP; 15–49 cm turn toward the clearer side if side range ≥40 cm, otherwise STOP; ≥50 cm FORWARD. Evaluate a held-out set and add a deterministic invalid/critical-input stop override. The learned approximation and virtual commands are not a safety-certified controller.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. How does a trained classifier differ from a rule controller?
2. What are features and target labels here?
3. What does a decision tree depth limit control?
4. How can a confusion matrix reveal unsafe errors?
5. Why use a separate invalid-input override?

## Algorithm / flow
1. Prepare synthetic input or built-in data and the fixed assumptions.
2. Instantiate the model / policy or virtual sensor formula.
3. Execute the program with its original parameters.
4. Observe the console/plots, record the supplied metrics and calculate the requested quantities.
5. Modify one controlled variable in the post-lab, rerun and compare. Retain the original run.

## Full runnable Python program
```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
rng = np.random.default_rng(7)
X = rng.uniform(5,100,(1500,3))
def policy(z):
    f,l,r = z
    if f<15: return 'STOP'
    if f>=50: return 'FORWARD'
    if max(l,r)<40: return 'STOP'
    return 'LEFT' if l>=r else 'RIGHT'
y = np.array([policy(z) for z in X])
A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)
m = DecisionTreeClassifier(max_depth=5,random_state=7).fit(A,a)
p = m.predict(B)
labels = ['STOP','LEFT','RIGHT','FORWARD']
print('raw accuracy',np.mean(p==b)); print(labels); print(confusion_matrix(b,p,labels=labels))
def guarded(z):
    if not np.isfinite(z).all() or np.any(z<=0) or z[0]<15: return 'STOP'
    return m.predict([z])[0]
g = np.array([guarded(z) for z in B])
print('guarded accuracy',np.mean(g==b))
for z in [np.array([10,80,80]),np.array([35,80,20]),np.array([np.nan,50,50])]:
    print(z,guarded(z))
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import numpy as np` | Import random sampling and numeric validation. |
| 2 | `from sklearn.model_selection import train_test_split` | Import a held-out evaluation split. |
| 3 | `from sklearn.tree import DecisionTreeClassifier` | Import a lightweight classification tree. |
| 4 | `from sklearn.metrics import confusion_matrix` | Import label-by-label error counting. |
| 5 | `rng = np.random.default_rng(7)` | Set a reproducible generator for synthetic range triples. |
| 6 | `X = rng.uniform(5,100,(1500,3))` | Generate forward, left and right distances in centimeters. |
| 7 | `def policy(z):` | Define the synthetic teacher policy that labels data. |
| 8 | `    f,l,r = z` | Unpack the three range features. |
| 9 | `    if f<15: return 'STOP'` | Mark critical forward distances as STOP. |
| 10 | `    if f>=50: return 'FORWARD'` | Mark unobstructed forward range as FORWARD. |
| 11 | `    if max(l,r)<40: return 'STOP'` | Stop when neither side has assumed clearance. |
| 12 | `    return 'LEFT' if l>=r else 'RIGHT'` | Otherwise select the side with more clearance. |
| 13 | `y = np.array([policy(z) for z in X])` | Generate class labels for all synthetic examples. |
| 14 | `A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)` | Split data while preserving class proportions. |
| 15 | `m = DecisionTreeClassifier(max_depth=5,random_state=7).fit(A,a)` | Train a shallow model to approximate the teacher policy. |
| 16 | `p = m.predict(B)` | Predict on the held-out set before applying an override. |
| 17 | `labels = ['STOP','LEFT','RIGHT','FORWARD']` | Specify a fixed class order for the matrix. |
| 18 | `print('raw accuracy',np.mean(p==b)); print(labels); print(confusion_matrix(b,p,labels=labels))` | Report raw accuracy and actual-vs-predicted class counts. |
| 19 | `def guarded(z):` | Wrap the classifier with deterministic fault handling. |
| 20 | `    if not np.isfinite(z).all() or np.any(z<=0) or z[0]<15: return 'STOP'` | Stop for missing, nonpositive or critical front distances. |
| 21 | `    return m.predict([z])[0]` | Otherwise use the learned navigation class. |
| 22 | `g = np.array([guarded(z) for z in B])` | Evaluate guarded predictions on held-out data. |
| 23 | `print('guarded accuracy',np.mean(g==b))` | Compare the guard-augmented accuracy with the raw model. |
| 24 | `for z in [np.array([10,80,80]),np.array([35,80,20]),np.array([np.nan,50,50])]:` | Test critical, turn and invalid edge cases explicitly. |
| 25 | `    print(z,guarded(z))` | Print simulated navigation commands for inspection. |

## Observation record

| Test scenario | Front / left / right (cm) | Expected policy | Guarded command | Correct? |
| --- | --- | --- | --- | --- |
| Critical | 10 / 80 / 80 |  |  |  |
| Turn candidate | 35 / 80 / 20 |  |  |  |
| Invalid | missing / 50 / 50 |  |  |  |
| Clear path | 70 / 30 / 30 |  |  |  |

## Interpretation and analysis
1. Record raw and guarded accuracy and identify the highest confusion-matrix off-diagonal count.
2. Test invalid and critical readings; explain what the guard covers and what it does not.
3. Discuss why synthetic labels and accuracy do not establish real-world safety.

## Post-lab activities
1. Vary max_depth between 2, 5 and 10; compare accuracy, node counts and errors in the STOP class.
2. Generate independent noisy boundary samples around 15, 40 and 50 cm; compare errors with the original policy.

## Viva practice
1. What is a teacher policy?
2. What is a confusion matrix?
3. Why do we use held-out samples?
4. What is an override?
5. Why is the model not safe for deployment solely on the basis of this lab?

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