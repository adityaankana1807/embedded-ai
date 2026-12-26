# Experiment 05 — Random Forest optimization for edge inference

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Optimize a Random Forest classifier by reducing the number of trees and limiting tree depth, thereby reducing memory requirements and prediction time.

## 2. What students will learn
Understand why tuning on held-out test data leaks information. Compare node count, model bytes, accuracy, balanced accuracy and latency; make a justified compact-model choice.

## 3. Background theory: Random Forest complexity and validation
A Random Forest aggregates multiple decision trees. Restrict n_estimators and max_depth to reduce complexity; evaluate both models using the same train/test split. Serialized pickle size is a reproducible storage proxy, not actual memory footprint. Repeated warmed batch predictions estimate elapsed runtime on the Colab host, not a microcontroller.

A forest uses a collection of decision trees trained on bootstrap samples. Restricting tree count or maximum depth can reduce complexity but may affect accuracy and minority-class performance. Node count and serialized file bytes are useful but distinct proxies; a forest with fewer nodes need not be faster under all runtimes.

**Mathematical interpretation and worked example:** For a complete binary tree with root at depth zero, the theoretical maximum at depth d is 2^(d+1)−1 nodes. Actual learned trees may be smaller. Speedup = baseline latency / candidate latency. Storage reduction (%) = 100×(baseline−candidate)/baseline.

**Operational flow:**  
```text
Synthetic classification → fixed split → baseline and compact forest → repeat timing → validation-only selection → held-out evaluation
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
1. For a full binary tree of depth 4, derive the maximum number of nodes and leaves. Estimate the upper bound on nodes for a 15-tree forest.
2. Explain the bias–variance implications of decreasing the number of estimators versus decreasing maximum depth.
3. Why use identical stratified training/test partitions and seeds for baseline and compact models? Explain potential evaluation bias.
4. A baseline takes 8 ms per batch and stores 400 KB; a compact forest takes 2.5 ms and stores 90 KB. Calculate speedup and percentage reduction in storage.
5. Propose an objective for selecting a forest subject to a minimum test accuracy and a file-size limit. Distinguish serialized size from peak RAM.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_05_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_05_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
12. `output_dir.mkdir(parents=True,exist_ok=True)` — Create output folder if necessary; reruns reuse it.
13. `print('Python:',sys.version.split()[0],'NumPy:',np.__version__,'pandas:',pd.__version__,'scikit-learn:',sklearn.__version__)` — Report package versions for reproducible student records.
14. `print('Runtime output folder:',output_dir)` — Display where generated CSV and model files will be written.
15. `pd.set_option('display.max_columns',20)` — Allow informative observation tables without hiding too many columns.

**What to observe:** Check Python and library versions and note the output directory.

## Code cell 2 — Baseline implementation — step 1

Run this baseline block in order. It starts with `import pickle, time, numpy as np` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
import pickle, time, numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
X,y = make_classification(n_samples=1000,n_features=8,n_informative=5,random_state=7)
A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)
configs = [('baseline',100,None),('compact',15,4)]
```


### Line-by-line explanation

1. `import pickle, time, numpy as np` — Load serialization, elapsed-time measurement and numeric helpers.
2. `from sklearn.datasets import make_classification` — Generate a labelled synthetic classification dataset.
3. `from sklearn.model_selection import train_test_split` — Import a helper to isolate held-out samples.
4. `from sklearn.ensemble import RandomForestClassifier` — Import the ensemble classifier.
5. `X,y = make_classification(n_samples=1000,n_features=8,n_informative=5,random_state=7)` — Create 1000 examples with eight features.
6. `A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)` — Make a stratified 75/25 split.
7. `configs = [('baseline',100,None),('compact',15,4)]` — Compare 100 unrestricted trees vs 15 trees with depth limit four.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `for name,n,depth in configs:` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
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


### Line-by-line explanation

1. `for name,n,depth in configs:` — Repeat training and measurement for each configuration.
2. `    m = RandomForestClassifier(n_estimators=n,max_depth=depth,random_state=7,n_jobs=1)` — Construct the model with explicitly controlled complexity.
3. `    m.fit(A,a)` — Train on the same training split each time.
4. `    m.predict(B)` — Warm up the prediction path outside timing.
5. `    times = []` — Store repeated batch times for a representative median.
6. `    for _ in range(10):` — Repeat whole-test-set prediction ten times.
7. `        t = time.perf_counter()` — Read the high-resolution elapsed-time clock before prediction.
8. `        p = m.predict(B)` — Predict all held-out labels.
9. `        times.append((time.perf_counter()-t)*1000)` — Record elapsed milliseconds for this batch.
10. `    size = len(pickle.dumps(m,protocol=4))` — Estimate storage by counting serialized model bytes.
11. `    nodes = sum(t.tree_.node_count for t in m.estimators_)` — Count all nodes in the constituent trees.
12. `    print(name,'accuracy',np.mean(p==b),'bytes',size,'nodes',nodes,'median ms',np.median(times))` — Report accuracy, storage proxy, model complexity and batch latency.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Inspect complexity with a training-only validation study

Use a validation split carved out of the original training partition. The held-out test partition remains untouched during configuration selection. Serialized size and node count are different complexity proxies.


```python
from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,ConfusionMatrixDisplay
train_X,val_X,train_y,val_y = train_test_split(A,a,test_size=.25,stratify=a,random_state=11)
print('Training:',train_X.shape,'Validation:',val_X.shape,'Test:',B.shape)
candidate_configs = [(8,3),(20,5),(40,7),(60,None)]
validation_rows = []
forest_models = {}
for trees,depth in candidate_configs:
    candidate = RandomForestClassifier(n_estimators=trees,max_depth=depth,random_state=7,n_jobs=1)
    tick = time.perf_counter()
    candidate.fit(train_X,train_y)
    fit_ms = (time.perf_counter()-tick)*1000
    pred = candidate.predict(val_X)
    timings = []
    for _ in range(12):
        tick = time.perf_counter_ns()
        candidate.predict(val_X)
        timings.append((time.perf_counter_ns()-tick)/1e6)
    node_count = sum(tree.tree_.node_count for tree in candidate.estimators_)
    actual_depth = max(tree.tree_.max_depth for tree in candidate.estimators_)
    model_bytes = len(pickle.dumps(candidate,protocol=4))
    name = f'{trees} trees / depth {depth}'
    forest_models[name] = candidate
    validation_rows.append([name,trees,str(depth),actual_depth,node_count,model_bytes,accuracy_score(val_y,pred),balanced_accuracy_score(val_y,pred),fit_ms,np.median(timings),np.percentile(timings,95)])
summary = pd.DataFrame(validation_rows,columns=['config','trees','depth_limit','actual_depth','nodes','serialized_bytes','validation_accuracy','balanced_accuracy','host_fit_ms','host_median_batch_ms','host_p95_batch_ms'])
print(summary.round(4).to_string(index=False))
```


### Line-by-line explanation

1. `from sklearn.metrics import accuracy_score,balanced_accuracy_score,classification_report,ConfusionMatrixDisplay` — Import accuracy metrics and evaluation displays.
2. `train_X,val_X,train_y,val_y = train_test_split(A,a,test_size=.25,stratify=a,random_state=11)` — Reserve a validation set entirely within the original training set.
3. `print('Training:',train_X.shape,'Validation:',val_X.shape,'Test:',B.shape)` — Check that the test split is kept separate.
4. `candidate_configs = [(8,3),(20,5),(40,7),(60,None)]` — Define four illustrative forest configurations with varied complexity.
5. `validation_rows = []` — Prepare a container for configuration-level metrics.
6. `forest_models = {}` — Retain each fitted candidate for analysis later.
7. `for trees,depth in candidate_configs:` — Evaluate candidates in a reproducible order.
8. `    candidate = RandomForestClassifier(n_estimators=trees,max_depth=depth,random_state=7,n_jobs=1)` — Instantiate a forest with the selected size and one worker for fair timing.
9. `    tick = time.perf_counter()` — Begin training-time measurement.
10. `    candidate.fit(train_X,train_y)` — Train only on the inner training split.
11. `    fit_ms = (time.perf_counter()-tick)*1000` — Calculate host training duration, separate from prediction.
12. `    pred = candidate.predict(val_X)` — Predict on the validation partition and warm the prediction path.
13. `    timings = []` — Collect repeated validation-batch durations.
14. `    for _ in range(12):` — Repeat to reduce the influence of one unusual timing.
15. `        tick = time.perf_counter_ns()` — Start a high-resolution clock.
16. `        candidate.predict(val_X)` — Predict the identical validation batch.
17. `        timings.append((time.perf_counter_ns()-tick)/1e6)` — Store elapsed milliseconds.
18. `    node_count = sum(tree.tree_.node_count for tree in candidate.estimators_)` — Sum node counts across all component decision trees.
19. `    actual_depth = max(tree.tree_.max_depth for tree in candidate.estimators_)` — Obtain actual maximum learned depth rather than assuming the configured limit was reached.
20. `    model_bytes = len(pickle.dumps(candidate,protocol=4))` — Estimate serialized storage in bytes using one consistent protocol.
21. `    name = f'{trees} trees / depth {depth}'` — Build a readable identifier for the configuration.
22. `    forest_models[name] = candidate` — Retain the fitted model without retraining on the test partition.
23. `    validation_rows.append([name,trees,str(depth),actual_depth,node_count,model_bytes,accuracy_score(val_y,pred),balanced_accuracy_score(val_y,pred),fit_ms,np.median(timings),np.percentile(timings,95)])` — Store quality, storage, complexity and timing metrics.
24. `summary = pd.DataFrame(validation_rows,columns=['config','trees','depth_limit','actual_depth','nodes','serialized_bytes','validation_accuracy','balanced_accuracy','host_fit_ms','host_median_batch_ms','host_p95_batch_ms'])` — Form a configuration-level validation table.
25. `print(summary.round(4).to_string(index=False))` — Compare results in consistent units.

**What to observe:** This validation exercise is more rigorous than choosing a configuration using test-set results. It uses modest settings so CPU Colab runtimes remain practical.

## Code cell 5 — Choose a compact forest and evaluate only once

Choose the smallest serialized candidate within three percentage points of the highest validation accuracy, then evaluate the chosen configuration on the held-out data. Refit on the complete training partition before final evaluation.


```python
best_validation = summary.validation_accuracy.max()
eligible = summary[summary.validation_accuracy >= best_validation-.03]
selected = eligible.sort_values(['serialized_bytes','host_median_batch_ms']).iloc[0]
print('Selected from validation:',selected['config'])
selected_depth = None if selected.depth_limit=='None' else int(selected.depth_limit)
final_model = RandomForestClassifier(n_estimators=int(selected.trees),max_depth=selected_depth,random_state=7,n_jobs=1)
final_model.fit(A,a)
final_predictions = final_model.predict(B)
results = pd.DataFrame({'actual':b,'prediction':final_predictions})
results['correct']=results.actual==results.prediction
print(classification_report(b,final_predictions,zero_division=0))
ConfusionMatrixDisplay.from_predictions(b,final_predictions,cmap='Blues')
plt.title('Held-out test: selected compact forest'); plt.show()
fig,axes=plt.subplots(1,2,figsize=(11,4))
axes[0].scatter(summary.serialized_bytes/1024,summary.validation_accuracy)
axes[0].set(xlabel='File size (KiB)',ylabel='Validation accuracy')
axes[1].scatter(summary.nodes,summary.host_median_batch_ms)
axes[1].set(xlabel='Total tree nodes',ylabel='Host batch median (ms)')
for ax, column in zip(axes,['serialized_bytes','nodes']):
    for row in summary.itertuples():
        xpos=row.serialized_bytes/1024 if column=='serialized_bytes' else row.nodes
        ypos=row.validation_accuracy if column=='serialized_bytes' else row.host_median_batch_ms
        ax.annotate(str(row.trees),(xpos,ypos),xytext=(4,4),textcoords='offset points')
plt.tight_layout(); plt.show()
print('Final test accuracy:',results.correct.mean(),'Final file bytes:',len(pickle.dumps(final_model,protocol=4)))
```


### Line-by-line explanation

1. `best_validation = summary.validation_accuracy.max()` — Find the strongest validation accuracy among candidates.
2. `eligible = summary[summary.validation_accuracy >= best_validation-.03]` — Apply a selected absolute tolerance of three percentage points.
3. `selected = eligible.sort_values(['serialized_bytes','host_median_batch_ms']).iloc[0]` — Select the smallest eligible model, breaking ties by latency.
4. `print('Selected from validation:',selected['config'])` — Explain that selection precedes test evaluation.
5. `selected_depth = None if selected.depth_limit=='None' else int(selected.depth_limit)` — Convert the recorded depth setting back to the estimator parameter.
6. `final_model = RandomForestClassifier(n_estimators=int(selected.trees),max_depth=selected_depth,random_state=7,n_jobs=1)` — Instantiate one compact candidate with the validated configuration.
7. `final_model.fit(A,a)` — Refit using all original training examples, including the validation subset.
8. `final_predictions = final_model.predict(B)` — Evaluate once on the previously untouched held-out test features.
9. `results = pd.DataFrame({'actual':b,'prediction':final_predictions})` — Store per-sample test decisions.
10. `results['correct']=results.actual==results.prediction` — Mark whether each test prediction is correct.
11. `print(classification_report(b,final_predictions,zero_division=0))` — Inspect class-wise precision, recall and F1.
12. `ConfusionMatrixDisplay.from_predictions(b,final_predictions,cmap='Blues')` — Show error counts for the selected model.
13. `plt.title('Held-out test: selected compact forest'); plt.show()` — Label the final evaluation separately from validation.
14. `fig,axes=plt.subplots(1,2,figsize=(11,4))` — Create quality-versus-resource plots.
15. `axes[0].scatter(summary.serialized_bytes/1024,summary.validation_accuracy)` — Plot validation accuracy against serialized KiB.
16. `axes[0].set(xlabel='File size (KiB)',ylabel='Validation accuracy')` — Label the resource-quality trade-off.
17. `axes[1].scatter(summary.nodes,summary.host_median_batch_ms)` — Compare model complexity with host prediction duration.
18. `axes[1].set(xlabel='Total tree nodes',ylabel='Host batch median (ms)')` — Identify the timing and complexity units.
19. `for ax, column in zip(axes,['serialized_bytes','nodes']):` — Add a tree-count label to each chart.
20. `    for row in summary.itertuples():` — Visit every candidate record.
21. `        xpos=row.serialized_bytes/1024 if column=='serialized_bytes' else row.nodes` — Select the correct x-coordinate for the current plot.
22. `        ypos=row.validation_accuracy if column=='serialized_bytes' else row.host_median_batch_ms` — Select the appropriate measured y-coordinate.
23. `        ax.annotate(str(row.trees),(xpos,ypos),xytext=(4,4),textcoords='offset points')` — Annotate the number of trees rather than crowding the chart with full configuration names.
24. `plt.tight_layout(); plt.show()` — Display the two trade-off visualizations.
25. `print('Final test accuracy:',results.correct.mean(),'Final file bytes:',len(pickle.dumps(final_model,protocol=4)))` — Distinguish final test performance from validation selection metrics.

**What to observe:** The selected forest may not be the highest-accuracy candidate. Students should explain how the validation constraint balances deployment objectives.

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

The complete program executed sequentially in the local host Python environment and produced 250 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| actual | prediction | correct |
| --- | --- | --- |
| 0 | 0 | True |
| 0 | 1 | False |
| 1 | 1 | True |
| 1 | 1 | True |
| 1 | 1 | True |

**Preview of summary.csv**

| config | trees | depth_limit | actual_depth | nodes | serialized_bytes | validation_accuracy | balanced_accuracy | host_fit_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 8 trees / depth 3 | 8 | 3 | 3 | 112 | 12724 | 0.7819 | 0.7819 | 22.12 |
| 20 trees / depth 5 | 20 | 5 | 5 | 792 | 70817 | 0.7979 | 0.7979 | 32.1 |
| 40 trees / depth 7 | 40 | 7 | 7 | 2938 | 248615 | 0.8511 | 0.8511 | 67.02 |
| 60 trees / depth None | 60 | missing | 17 | 7402 | 611819 | 0.8511 | 0.8511 | 123.5 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Model | Accuracy | Size (bytes) | Nodes | Median batch ms |
| --- | --- | --- | --- | --- |
| Baseline |  |  |  |  |
| Compact |  |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Calculate percent model size reduction and batch-time speedup.
2. Discuss the accuracy versus complexity trade-off using your measured values.
3. Explain why repeat timing and warmup are necessary.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Perform a grid study with tree counts 5, 15, 30 and 100 and depths 2, 4 and 8. Use one fixed stratified split; measure accuracy, node counts, serialized bytes and median latency after warm-up. Identify Pareto-efficient models and justify the selected model under a 95% relative-accuracy constraint.
2. Introduce a controlled class imbalance and repeat the baseline/compact comparison. Report balanced accuracy, minority recall and confusion matrices along with size. Explain how selection would differ from accuracy-only selection.

## Advanced viva voce
1. Why may storage decrease nonlinearly with maximum depth?
2. If two forests have equal accuracy, can the faster model necessarily be inferred from tree count alone?
3. Why use warmed repeated timings and a median rather than one prediction time?
4. How can a fixed random state help reproducibility but conceal variability?
5. How would the final choice change if minority-class recall is more important than average accuracy?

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
- RandomForestClassifier: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
