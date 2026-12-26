# Experiment 06 — SVM optimization using scaling and reduced model complexity

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Implement an SVM classification model and optimize it for edge deployment using feature scaling and reduced model complexity.

## 2. What students will learn
Compare preprocessing statistics, decision families and resource proxies without mixing data leakage into the evaluation. This dataset is a classification demonstration, not clinical diagnosis.

## 3. Background theory: SVM decision boundaries and feature scale
Support vector machines separate classes using a learned margin. StandardScaler standardizes a feature with z = (x−mean)/standard deviation; use a fitted Pipeline to prevent test leakage. Compare a scaled RBF SVC and a scaled linear SVM (LinearSVC). The linear model stores weights rather than evaluating an RBF kernel against support vectors. Performance depends on data.

Linear SVM prediction depends on a weight vector and intercept. RBF SVC evaluates similarity to learned support vectors, which can increase per-example arithmetic and storage. Standardization changes feature scale; both preprocessing and classification should be included in operational inference timing.

**Mathematical interpretation and worked example:** StandardScaler uses z=(x−μ_train)/σ_train. If μ=20 and σ=5, x=30 maps to z=2. For an RBF kernel K(x,z)=exp(−γ||x−z||²), feature magnitudes directly affect distances. C controls regularization trade-offs; gamma controls kernel locality.

**Operational flow:**  
```text
Built-in numeric dataset → partition → scaling pipeline → RBF/linear SVM → training-only CV → test metrics and inference timing
```

**Important boundary:** Only actual host computation, serialized artifact sizes and software metrics are measured. Sensor observations, device profiles and physical-system timing are simulated or assumed where indicated. Do not label them as device measurements.

## 4. How to execute in Google Colab
1. Open https://colab.research.google.com/. From the public repository, click **Open in Colab**, or choose File → Upload notebook and select the matching IPYNB.
2. Connect to a standard Python 3 CPU runtime. Hardware accelerators and physical embedded boards are not needed.
3. Read the explanation preceding each code cell. Run the selected cell using Shift+Enter; execute from the top downward. A variable created in an earlier block is required by later cells.
4. If an import is missing, install the missing package in a separate cell (e.g. `%pip install numpy pandas matplotlib scikit-learn`), restart the runtime if prompted, and rerun all cells.
5. Inspect intermediate arrays, data tables, figures and metrics after each cell. If a cell fails, read the traceback, fix the first error and rerun dependent cells. Never copy an output from a previous run into your record as if measured now.
6. The last cell writes observation and runtime CSV files into the Colab runtime directory. Use the left Files pane to download artifacts. Choose File → Save a copy in Drive for your own notebook. No Drive mount is required.
7. Complete the student workbook independently: write the program in the blank in-lab pages, record the actual outputs and perform the advanced post-lab work.



## 5. Advanced pre-lab questions (before running)
1. Given a training mean of 20 and standard deviation 5, standardize x = 10, 20 and 35. Explain how using test-set statistics causes leakage.
2. Derive the linear SVM decision function w·x + b. Contrast its per-sample operations with an RBF SVC decision involving support vectors.
3. Explain how the parameters C and gamma affect margin violations, boundary flexibility and potential overfitting.
4. Why does placing StandardScaler inside a Pipeline matter when fitting and evaluating models? Specify when fit and transform execute.
5. Design a fair comparison between scaled RBF and LinearSVC using accuracy, minority recall, serialized bytes and repeated single-sample latency.

## Code cell 1 — Runtime setup and reproducibility

Start each notebook with standard scientific-computing imports. The setup reports package versions and creates only a local runtime directory.


```python
import sys
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
base_seed=7
np.random.seed(base_seed)
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_06_outputs'
output_dir.mkdir(parents=True,exist_ok=True)
print('Python:',sys.version.split()[0],'NumPy:',np.__version__,'pandas:',pd.__version__,'scikit-learn:',sklearn.__version__)
print('Runtime output folder:',output_dir)
pd.set_option('display.max_columns',20)
```


### Line-by-line explanation

1. `import sys` — Inspect the active Python runtime version.
2. `import os` — Use operating-system utilities to identify the runtime.
3. `import time` — Import elapsed-time measurement for host benchmarks.
4. `from pathlib import Path` — Provide portable output-file paths.
5. `import numpy as np` — Import numerical arrays and reproducible random sampling.
6. `import pandas as pd` — Enable labeled tables, comparative metrics and CSV export.
7. `import matplotlib.pyplot as plt` — Draw experiment figures and intermediate diagnostics.
8. `import sklearn` — Print the machine-learning library version for reproducibility.
9. `base_seed=7` — Store the standard classroom random seed.
10. `np.random.seed(base_seed)` — Initialize the traditional NumPy random generator; dedicated default_rng seeds are set in the experiments.
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_06_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
12. `output_dir.mkdir(parents=True,exist_ok=True)` — Create output folder if necessary; reruns reuse it.
13. `print('Python:',sys.version.split()[0],'NumPy:',np.__version__,'pandas:',pd.__version__,'scikit-learn:',sklearn.__version__)` — Report package versions for reproducible student records.
14. `print('Runtime output folder:',output_dir)` — Display where generated CSV and model files will be written.
15. `pd.set_option('display.max_columns',20)` — Allow informative observation tables without hiding too many columns.

**What to observe:** Check Python and library versions and note the output directory.

## Code cell 2 — Baseline implementation — step 1

Run this baseline block in order. It starts with `import numpy as np, pickle, time` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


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
```


### Line-by-line explanation

1. `import numpy as np, pickle, time` — Import arrays, serialization and timing utilities.
2. `from sklearn.datasets import load_breast_cancer` — Load a standard built-in numeric classification dataset for educational benchmarking.
3. `from sklearn.model_selection import train_test_split` — Import train/test splitting.
4. `from sklearn.preprocessing import StandardScaler` — Import training-fitted standardization.
5. `from sklearn.pipeline import make_pipeline` — Combine scaling and classification in one model.
6. `from sklearn.svm import SVC, LinearSVC` — Import nonlinear kernel SVM and compact linear SVM.
7. `X,y = load_breast_cancer(return_X_y=True)` — Obtain feature matrix and target labels (no patient diagnosis task).
8. `A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)` — Hold out 25 percent of examples for evaluation.
9. `models = [('RBF',SVC(C=1,kernel='rbf')),('Linear',LinearSVC(C=.1,max_iter=10000,random_state=7))]` — Choose a nonlinear baseline and lower-complexity linear alternative.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `for name,clf in models:` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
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


### Line-by-line explanation

1. `for name,clf in models:` — Process the two models with the same protocol.
2. `    m = make_pipeline(StandardScaler(),clf)` — Fit scaling only with the training set inside the pipeline.
3. `    m.fit(A,a)` — Learn training feature statistics and the decision function.
4. `    m.predict(B)` — Warm up the inference path.
5. `    times = []` — Collect repeated batch latencies.
6. `    for _ in range(10):` — Repeat prediction ten times.
7. `        t = time.perf_counter(); p = m.predict(B)` — Start the timer and predict the held-out features.
8. `        times.append((time.perf_counter()-t)*1000)` — Convert elapsed seconds to milliseconds.
9. `    print(name,np.mean(p==b),'bytes',len(pickle.dumps(m,protocol=4)),'ms',np.median(times))` — Print test accuracy, serialized bytes and median batch latency.
10. `    print('support vectors' if name=='RBF' else 'linear weights',len(clf.support_) if name=='RBF' else clf.coef_.size)` — Report an appropriate complexity indicator for each classifier.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Inspect feature scaling and select a linear model without test leakage

A feature scaler estimates its statistics from training data only. Demonstrate the transformed distributions, then conduct a small training-only validation study using the scaled linear pipeline.


```python
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold,cross_val_score
feature_scaler = StandardScaler().fit(A)
scaled_A = feature_scaler.transform(A)
scaled_B = feature_scaler.transform(B)
feature_names = load_breast_cancer().feature_names
scale_audit = pd.DataFrame({'feature':feature_names,'training_mean':feature_scaler.mean_,'training_scale':feature_scaler.scale_,'scaled_training_mean':scaled_A.mean(axis=0),'scaled_training_std':scaled_A.std(axis=0),'scaled_test_mean':scaled_B.mean(axis=0)})
print(scale_audit.iloc[:8].round(4).to_string(index=False))
fig,axes=plt.subplots(1,2,figsize=(10,4))
axes[0].hist(A[:,0],bins=20,color='steelblue'); axes[0].set_title('Raw feature 0')
axes[1].hist(scaled_A[:,0],bins=20,color='teal'); axes[1].set_title('Standardized feature 0')
plt.tight_layout(); plt.show()
cv = StratifiedKFold(n_splits=4,shuffle=True,random_state=17)
cv_rows = []
for c_value in [.05,.5,5.0]:
    estimator = make_pipeline(StandardScaler(),LinearSVC(C=c_value,max_iter=10000,random_state=7))
    scores = cross_val_score(estimator,A,a,cv=cv,scoring='balanced_accuracy')
    cv_rows.append([c_value,scores.mean(),scores.std()])
cv_table = pd.DataFrame(cv_rows,columns=['C','cv_balanced_accuracy','fold_std'])
print(cv_table.round(4).to_string(index=False))
best_C = float(cv_table.sort_values('cv_balanced_accuracy',ascending=False).iloc[0].C)
print('Selected C:',best_C)
```


### Line-by-line explanation

1. `from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,ConfusionMatrixDisplay` — Import class-wise classification and matrix visualization.
2. `from sklearn.model_selection import StratifiedKFold,cross_val_score` — Import stratified cross-validation within the training partition.
3. `feature_scaler = StandardScaler().fit(A)` — Fit mean and scale using the original training partition only.
4. `scaled_A = feature_scaler.transform(A)` — Transform training features with fitted parameters.
5. `scaled_B = feature_scaler.transform(B)` — Apply the same fitted transform to test inputs without refitting.
6. `feature_names = load_breast_cancer().feature_names` — Retrieve names from the built-in educational dataset.
7. `scale_audit = pd.DataFrame({'feature':feature_names,'training_mean':feature_scaler.mean_,'training_scale':feature_scaler.scale_,'scaled_training_mean':scaled_A.mean(axis=0),'scaled_training_std':scaled_A.std(axis=0),'scaled_test_mean':scaled_B.mean(axis=0)})` — Build a table comparing raw and transformed feature statistics.
8. `print(scale_audit.iloc[:8].round(4).to_string(index=False))` — Inspect the first eight features rather than overloading the output.
9. `fig,axes=plt.subplots(1,2,figsize=(10,4))` — Allocate two feature-distribution plots.
10. `axes[0].hist(A[:,0],bins=20,color='steelblue'); axes[0].set_title('Raw feature 0')` — Display the unscaled training distribution.
11. `axes[1].hist(scaled_A[:,0],bins=20,color='teal'); axes[1].set_title('Standardized feature 0')` — Display the training-only standardized distribution.
12. `plt.tight_layout(); plt.show()` — Visually compare two scales.
13. `cv = StratifiedKFold(n_splits=4,shuffle=True,random_state=17)` — Create repeatable stratified folds within training data.
14. `cv_rows = []` — Store validation results for each candidate C.
15. `for c_value in [.05,.5,5.0]:` — Evaluate three illustrative regularization choices.
16. `    estimator = make_pipeline(StandardScaler(),LinearSVC(C=c_value,max_iter=10000,random_state=7))` — Wrap each linear classifier with scaling so every fold fits its own statistics.
17. `    scores = cross_val_score(estimator,A,a,cv=cv,scoring='balanced_accuracy')` — Evaluate balanced accuracy across training-only folds.
18. `    cv_rows.append([c_value,scores.mean(),scores.std()])` — Store mean and standard deviation to reveal fold variability.
19. `cv_table = pd.DataFrame(cv_rows,columns=['C','cv_balanced_accuracy','fold_std'])` — Build a training-only model-selection table.
20. `print(cv_table.round(4).to_string(index=False))` — Inspect validation performance without selecting from test results.
21. `best_C = float(cv_table.sort_values('cv_balanced_accuracy',ascending=False).iloc[0].C)` — Select the training-validated value with the highest mean balanced accuracy.
22. `print('Selected C:',best_C)` — Report the selected parameter explicitly.

**What to observe:** This expands the basic scaling experiment and demonstrates leakage-safe model selection. The clinical dataset is used as a numeric classification benchmark, not a diagnostic tool.

## Code cell 5 — Compare end-to-end model inference and class-wise errors

Measure complete Pipeline.predict, including the scaling step. Compare model size, balanced accuracy, and host latency for a scaled nonlinear model and validation-selected linear pipeline.


```python
compare_models = [('Scaled RBF',make_pipeline(StandardScaler(),SVC(C=1,kernel='rbf'))),('Selected Linear',make_pipeline(StandardScaler(),LinearSVC(C=best_C,max_iter=10000,random_state=7)))]
audit_rows,detail_frames = [],[]
fig,axes = plt.subplots(1,2,figsize=(10,4))
for ax,(name,pipe) in zip(axes,compare_models):
    pipe.fit(A,a)
    predicted=pipe.predict(B)
    warm=pipe.predict(B[:1])
    times=[]
    for repeat in range(30):
        row=B[repeat%len(B):repeat%len(B)+1]
        tick=time.perf_counter_ns()
        pipe.predict(row)
        times.append((time.perf_counter_ns()-tick)/1e6)
    classifier=pipe.steps[-1][1]
    complexity=len(classifier.support_) if hasattr(classifier,'support_') else classifier.coef_.size
    audit_rows.append([name,accuracy_score(b,predicted),balanced_accuracy_score(b,predicted),len(pickle.dumps(pipe,protocol=4)),complexity,np.median(times),np.percentile(times,95)])
    detail_frames.append(pd.DataFrame({'variant':name,'actual':b,'prediction':predicted}))
    print(name); print(classification_report(b,predicted,zero_division=0))
    ConfusionMatrixDisplay.from_predictions(b,predicted,ax=ax,colorbar=False,cmap='Blues')
    ax.set_title(name)
plt.tight_layout(); plt.show()
results=pd.concat(detail_frames,ignore_index=True)
summary=pd.DataFrame(audit_rows,columns=['model','accuracy','balanced_accuracy','serialized_bytes','support_vectors_or_weights','median_single_ms','p95_single_ms'])
print(summary.round(4).to_string(index=False))
scale_audit.to_csv(output_dir/'scaling_audit.csv',index=False)
cv_table.to_csv(output_dir/'training_only_validation.csv',index=False)
```


### Line-by-line explanation

1. `compare_models = [('Scaled RBF',make_pipeline(StandardScaler(),SVC(C=1,kernel='rbf'))),('Selected Linear',make_pipeline(StandardScaler(),LinearSVC(C=best_C,max_iter=10000,random_state=7)))]` — Define comparators using the same training and test partition.
2. `audit_rows,detail_frames = [],[]` — Prepare comparative metrics and per-example records.
3. `fig,axes = plt.subplots(1,2,figsize=(10,4))` — Create a confusion-matrix canvas for both pipelines.
4. `for ax,(name,pipe) in zip(axes,compare_models):` — Evaluate models with aligned plots.
5. `    pipe.fit(A,a)` — Fit preprocessing and classifier on the training partition.
6. `    predicted=pipe.predict(B)` — Predict all held-out examples.
7. `    warm=pipe.predict(B[:1])` — Warm single-example prediction before the timing loop.
8. `    times=[]` — Collect repeated end-to-end one-sample prediction times.
9. `    for repeat in range(30):` — Repeat using test samples in deterministic order.
10. `        row=B[repeat%len(B):repeat%len(B)+1]` — Select one row without dropping the batch dimension.
11. `        tick=time.perf_counter_ns()` — Start timing before pipeline preprocessing.
12. `        pipe.predict(row)` — Include both standardization and classifier execution.
13. `        times.append((time.perf_counter_ns()-tick)/1e6)` — Record elapsed milliseconds.
14. `    classifier=pipe.steps[-1][1]` — Retrieve the trained classifier from the final pipeline step.
15. `    complexity=len(classifier.support_) if hasattr(classifier,'support_') else classifier.coef_.size` — Count support vectors or linear weights as appropriate for the model family.
16. `    audit_rows.append([name,accuracy_score(b,predicted),balanced_accuracy_score(b,predicted),len(pickle.dumps(pipe,protocol=4)),complexity,np.median(times),np.percentile(times,95)])` — Record quality, storage, complexity proxy, median and tail latency.
17. `    detail_frames.append(pd.DataFrame({'variant':name,'actual':b,'prediction':predicted}))` — Retain individual predictions for reproducibility.
18. `    print(name); print(classification_report(b,predicted,zero_division=0))` — Print class-wise results for error diagnosis.
19. `    ConfusionMatrixDisplay.from_predictions(b,predicted,ax=ax,colorbar=False,cmap='Blues')` — Show confusion values on the matching subplot.
20. `    ax.set_title(name)` — Distinguish pipeline variants.
21. `plt.tight_layout(); plt.show()` — Display the side-by-side evaluation.
22. `results=pd.concat(detail_frames,ignore_index=True)` — Combine per-sample output records.
23. `summary=pd.DataFrame(audit_rows,columns=['model','accuracy','balanced_accuracy','serialized_bytes','support_vectors_or_weights','median_single_ms','p95_single_ms'])` — Assemble the comparison table.
24. `print(summary.round(4).to_string(index=False))` — Compare independent quality and resource metrics.
25. `scale_audit.to_csv(output_dir/'scaling_audit.csv',index=False)` — Export fitted-feature statistics for the student record.
26. `cv_table.to_csv(output_dir/'training_only_validation.csv',index=False)` — Preserve the training-fold model-selection table.

**What to observe:** Model storage and runtime complexity are related but distinct. Never infer that the smaller model is always the better classifier.

## Code cell 6 — Export observations and reproducibility record

The notebook writes outputs only inside its local working directory. Download them from Colab after the run.


```python
assert isinstance(results,pd.DataFrame) and len(results)>0
results.to_csv(output_dir/'observations.csv',index=False)
if 'summary' in globals() and isinstance(summary,pd.DataFrame):
    summary.to_csv(output_dir/'summary.csv',index=False)
metadata=pd.DataFrame([{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'seed':base_seed,'observation_rows':len(results),'mode':'software simulation / host only'}])
metadata.to_csv(output_dir/'runtime_metadata.csv',index=False)
print('Observation rows:',len(results))
print('Generated files:')
for file in sorted(output_dir.iterdir()):
    if file.is_file(): print(file.name, file.stat().st_size, 'bytes')
print('Download CSV/model files via the Colab Files pane; use File → Save a copy in Drive for your notebook.')
```


### Line-by-line explanation

1. `assert isinstance(results,pd.DataFrame) and len(results)>0` — Confirm the experiment created a nonempty structured result table before exporting.
2. `results.to_csv(output_dir/'observations.csv',index=False)` — Save all detailed experiment observations locally with no implicit index column.
3. `if 'summary' in globals() and isinstance(summary,pd.DataFrame):` — Check for an experiment-specific summary table.
4. `    summary.to_csv(output_dir/'summary.csv',index=False)` — Export the aggregate metrics when available.
5. `metadata=pd.DataFrame([{'python':sys.version.split()[0],'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__,'seed':base_seed,'observation_rows':len(results),'mode':'software simulation / host only'}])` — Capture environment and scope metadata rather than claiming real hardware results.
6. `metadata.to_csv(output_dir/'runtime_metadata.csv',index=False)` — Export the runtime record for reproducibility.
7. `print('Observation rows:',len(results))` — Report the number of exported observations.
8. `print('Generated files:')` — Introduce a list of runtime artifacts.
9. `for file in sorted(output_dir.iterdir()):` — Visit all artifacts generated in the experiment folder.
10. `    if file.is_file(): print(file.name, file.stat().st_size, 'bytes')` — Print each actual file name and size.
11. `print('Download CSV/model files via the Colab Files pane; use File → Save a copy in Drive for your notebook.')` — Instruct students on manual submission without mounting Drive.

**What to observe:** Confirm observations.csv and runtime_metadata.csv exist; model-specific or summary CSV files may also be listed.

## Local validation example

The complete program executed sequentially in the local host Python environment and produced 286 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| variant | actual | prediction |
| --- | --- | --- |
| Scaled RBF | 1 | 1 |
| Scaled RBF | 0 | 0 |
| Scaled RBF | 1 | 1 |
| Scaled RBF | 1 | 1 |
| Scaled RBF | 1 | 1 |

**Preview of summary.csv**

| model | accuracy | balanced_accuracy | serialized_bytes | support_vectors_or_weights | median_single_ms | p95_single_ms |
| --- | --- | --- | --- | --- | --- | --- |
| Scaled RBF | 0.972 | 0.9739 | 30125 | 107 | 0.1553 | 0.4926 |
| Selected Linear | 0.972 | 0.9739 | 1942 | 30 | 0.1183 | 0.5833 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Model | Accuracy | File bytes | Median batch ms | Complexity indicator |
| --- | --- | --- | --- | --- |
| Scaled RBF |  |  |  |  |
| Scaled linear |  |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Compare both models on the same held-out examples.
2. Explain why scaling must be fitted on training samples only.
3. Evaluate whether a linear decision boundary is adequate for this dataset; avoid universal claims.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Compare unscaled RBF, scaled RBF and scaled LinearSVC using a fixed split and equal timing protocol. Report accuracy, balanced accuracy, support-vector or weight count, serialized bytes and latency. Explain which difference is attributable to scaling and which to model family.
2. Use stratified training-only validation to tune C over 0.01, 0.1, 1 and 10 for LinearSVC. Evaluate the selected model on the untouched test set; compare its size and accuracy to the scaled RBF baseline and discuss leakage prevention.

## Advanced viva voce
1. Why can a feature with large numerical units dominate an RBF distance?
2. Why is the number of support vectors relevant to nonlinear inference complexity?
3. What happens when C is very small or very large?
4. Why does preprocessing have to be included in an end-to-end latency comparison?
5. Can a linear SVM be considered better merely because it is smaller? State your decision criteria.

## Troubleshooting and submission checklist
- **ModuleNotFoundError:** install the specific missing library in a separate code cell. Use a compatible TensorFlow runtime for Experiment 04. Restart and run the full notebook in order if needed.
- **NameError:** a prerequisite cell was skipped. Run all earlier cells, preserving exact spelling and capitalization.
- **ValueError or shape error:** inspect array shapes and units; verify conversion types and batch shape; read the nearest validation checks.
- **Plot missing:** check that Matplotlib imports succeeded and run the full visualization block, including `plt.show()`.
- **Unexpected metrics:** inspect seeds, data ranges, invalid-sample policies, train/test split, parameter values, execution timing scope and library versions. Compare with your own baseline.
- Download observation CSVs and any model files from the Colab Files pane. Submit your saved notebook and fill the unruled student workbook. Do not report output from an unexecuted cell as a completed experiment.

## References
- Course handout, Embedded AI and Edge Computing (24CS02HF), 2026–27 Even Semester, official practicals and CO mapping, pp. 24–25.
- Google Colab FAQ: https://research.google.com/colaboratory/faq.html
- NumPy documentation: https://numpy.org/doc/
- pandas documentation: https://pandas.pydata.org/docs/
- Matplotlib documentation: https://matplotlib.org/stable/
- scikit-learn user guide: https://scikit-learn.org/stable/user_guide.html
- Python performance clock: https://docs.python.org/3/library/time.html#time.perf_counter
- SVC: https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
- StandardScaler: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
