# Experiment 13 — Lightweight machine learning for obstacle-aware navigation

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Implement a lightweight Machine Learning model for obstacle detection and intelligent navigation decisions.

## 2. What students will learn
Compare raw/guarded policy agreement, STOP recall, targeted boundary cases and limitations. Never claim real obstacle-avoidance safety from this experiment.

## 3. Background theory: Learned policy approximation and defensive input checks
Train a shallow decision tree from synthetic forward/left/right ranges and labels from an instructor-defined policy: <15 cm STOP; 15–49 cm turn toward the clearer side if side range ≥40 cm, otherwise STOP; ≥50 cm FORWARD. Evaluate a held-out set and add a deterministic invalid/critical-input stop override. The learned approximation and virtual commands are not a safety-certified controller.

A teacher policy generates synthetic labels for front/left/right range triples. A decision tree learns an approximation, not guaranteed exact rules. Accuracy can hide errors in critical classes. Explicit guards intercept selected invalid readings before inference but do not certify a vehicle safety function.

**Mathematical interpretation and worked example:** STOP recall = predicted STOP among true STOP divided by all reference STOP. A STOP→FORWARD confusion count can be more relevant than aggregate accuracy. Model complexity depends on actual learned depth and nodes. Boundary tests probe exact comparisons and guard precedence.

**Operational flow:**  
```text
Synthetic three-range examples → teacher labels → stratified split → shallow tree → guarded decisions → random and boundary evaluation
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
1. Write a decision table for the teacher policy using front, left and right distances. Derive the expected action for [14,80,90], [30,40,40], [30,39,39] and [50,5,5].
2. Compare model predictions with teacher-policy labels. Explain how label generation from the same logic can create an optimistic estimate of real-world generalization.
3. In a confusion matrix, a STOP row contains 40 STOP, 3 LEFT, 2 RIGHT and 5 FORWARD predictions. Calculate STOP recall and identify the most critical error type.
4. Explain the trade-off between tree depth, decision-boundary approximation and inference complexity. Propose a suitable test set with additional near-threshold samples.
5. Design deterministic guards for missing, non-finite, non-positive and critical front readings. Explain why guards do not certify a safe real-world controller.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_13_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_13_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
12. `output_dir.mkdir(parents=True,exist_ok=True)` — Create output folder if necessary; reruns reuse it.
13. `print('Python:',sys.version.split()[0],'NumPy:',np.__version__,'pandas:',pd.__version__,'scikit-learn:',sklearn.__version__)` — Report package versions for reproducible student records.
14. `print('Runtime output folder:',output_dir)` — Display where generated CSV and model files will be written.
15. `pd.set_option('display.max_columns',20)` — Allow informative observation tables without hiding too many columns.

**What to observe:** Check Python and library versions and note the output directory.

## Code cell 2 — Baseline implementation — step 1

Run this baseline block in order. It starts with `import numpy as np` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix
rng = np.random.default_rng(7)
X = rng.uniform(5,100,(1500,3))
```


### Line-by-line explanation

1. `import numpy as np` — Import random sampling and numeric validation.
2. `from sklearn.model_selection import train_test_split` — Import a held-out evaluation split.
3. `from sklearn.tree import DecisionTreeClassifier` — Import a lightweight classification tree.
4. `from sklearn.metrics import confusion_matrix` — Import label-by-label error counting.
5. `rng = np.random.default_rng(7)` — Set a reproducible generator for synthetic range triples.
6. `X = rng.uniform(5,100,(1500,3))` — Generate forward, left and right distances in centimeters.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `def policy(z):` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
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
```


### Line-by-line explanation

1. `def policy(z):` — Define the synthetic teacher policy that labels data.
2. `    f,l,r = z` — Unpack the three range features.
3. `    if f<15: return 'STOP'` — Mark critical forward distances as STOP.
4. `    if f>=50: return 'FORWARD'` — Mark unobstructed forward range as FORWARD.
5. `    if max(l,r)<40: return 'STOP'` — Stop when neither side has assumed clearance.
6. `    return 'LEFT' if l>=r else 'RIGHT'` — Otherwise select the side with more clearance.
7. `y = np.array([policy(z) for z in X])` — Generate class labels for all synthetic examples.
8. `A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)` — Split data while preserving class proportions.
9. `m = DecisionTreeClassifier(max_depth=5,random_state=7).fit(A,a)` — Train a shallow model to approximate the teacher policy.
10. `p = m.predict(B)` — Predict on the held-out set before applying an override.
11. `labels = ['STOP','LEFT','RIGHT','FORWARD']` — Specify a fixed class order for the matrix.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Baseline implementation — step 3

Run this baseline block in order. It starts with `print('raw accuracy',np.mean(p==b)); print(labels); print(confusion_matrix(b,p,labels=labels))` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
print('raw accuracy',np.mean(p==b)); print(labels); print(confusion_matrix(b,p,labels=labels))
def guarded(z):
    if not np.isfinite(z).all() or np.any(z<=0) or z[0]<15: return 'STOP'
    return m.predict([z])[0]
g = np.array([guarded(z) for z in B])
print('guarded accuracy',np.mean(g==b))
for z in [np.array([10,80,80]),np.array([35,80,20]),np.array([np.nan,50,50])]:
    print(z,guarded(z))
```


### Line-by-line explanation

1. `print('raw accuracy',np.mean(p==b)); print(labels); print(confusion_matrix(b,p,labels=labels))` — Report raw accuracy and actual-vs-predicted class counts.
2. `def guarded(z):` — Wrap the classifier with deterministic fault handling.
3. `    if not np.isfinite(z).all() or np.any(z<=0) or z[0]<15: return 'STOP'` — Stop for missing, nonpositive or critical front distances.
4. `    return m.predict([z])[0]` — Otherwise use the learned navigation class.
5. `g = np.array([guarded(z) for z in B])` — Evaluate guarded predictions on held-out data.
6. `print('guarded accuracy',np.mean(g==b))` — Compare the guard-augmented accuracy with the raw model.
7. `for z in [np.array([10,80,80]),np.array([35,80,20]),np.array([np.nan,50,50])]:` — Test critical, turn and invalid edge cases explicitly.
8. `    print(z,guarded(z))` — Print simulated navigation commands for inspection.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 5 — Analyze original learning and the deterministic guard

A learned classifier approximates an instructor-defined rule, while the guard handles some invalid and critical conditions. Analyze raw and guarded performance per class.


```python
from sklearn.metrics import classification_report,ConfusionMatrixDisplay
raw_predictions=m.predict(B)
guarded_predictions=np.array([guarded(row) for row in B])
test_results=pd.DataFrame(B,columns=['front_cm','left_cm','right_cm'])
test_results['teacher']=b
test_results['raw']=raw_predictions
test_results['guarded']=guarded_predictions
test_results['raw_correct']=test_results.raw==test_results.teacher
test_results['guarded_correct']=test_results.guarded==test_results.teacher
print(test_results.head(12).round(2).to_string(index=False))
print('Tree depth:',m.get_depth(),'leaves:',m.get_n_leaves(),'nodes:',m.tree_.node_count)
fig,axes=plt.subplots(1,2,figsize=(10,4))
stats=[]
for ax,column in zip(axes,['raw','guarded']):
    pred=test_results[column]
    cm=confusion_matrix(b,pred,labels=labels)
    ConfusionMatrixDisplay(cm,display_labels=labels).plot(ax=ax,cmap='Blues',colorbar=False)
    ax.set_title(column); ax.tick_params(axis='x',rotation=25)
    stop_mask=test_results.teacher=='STOP'
    stop_recall=(pred[stop_mask]=='STOP').mean()
    critical_errors=((test_results.teacher=='STOP')&(pred=='FORWARD')).sum()
    stats.append([column,(pred==test_results.teacher).mean(),stop_recall,critical_errors])
    print(column); print(classification_report(b,pred,labels=labels,zero_division=0))
plt.tight_layout(); plt.show()
summary=pd.DataFrame(stats,columns=['variant','test_accuracy','STOP_recall','STOP_to_FORWARD_count'])
print(summary.to_string(index=False))
```


### Line-by-line explanation

1. `from sklearn.metrics import classification_report,ConfusionMatrixDisplay` — Import class-wise accuracy metrics and confusion plotting.
2. `raw_predictions=m.predict(B)` — Use the original fitted shallow decision tree on the held-out input vectors.
3. `guarded_predictions=np.array([guarded(row) for row in B])` — Apply the deterministic guard before learned inference for every test vector.
4. `test_results=pd.DataFrame(B,columns=['front_cm','left_cm','right_cm'])` — Build an input-level observation table with physical-unit labels.
5. `test_results['teacher']=b` — Attach reference labels generated by the classroom teacher policy.
6. `test_results['raw']=raw_predictions` — Store the unguarded model decision.
7. `test_results['guarded']=guarded_predictions` — Store the guarded controller decision.
8. `test_results['raw_correct']=test_results.raw==test_results.teacher` — Track raw policy agreement.
9. `test_results['guarded_correct']=test_results.guarded==test_results.teacher` — Track guarded policy agreement.
10. `print(test_results.head(12).round(2).to_string(index=False))` — Inspect typical sensor vectors and corresponding actions.
11. `print('Tree depth:',m.get_depth(),'leaves:',m.get_n_leaves(),'nodes:',m.tree_.node_count)` — Report actual learned tree complexity.
12. `fig,axes=plt.subplots(1,2,figsize=(10,4))` — Allocate side-by-side confusion matrices.
13. `stats=[]` — Prepare policy-oriented metrics for raw and guarded outputs.
14. `for ax,column in zip(axes,['raw','guarded']):` — Evaluate the original model and guarded system separately.
15. `    pred=test_results[column]` — Select the appropriate command series.
16. `    cm=confusion_matrix(b,pred,labels=labels)` — Count reference versus predicted actions in a fixed class order.
17. `    ConfusionMatrixDisplay(cm,display_labels=labels).plot(ax=ax,cmap='Blues',colorbar=False)` — Render actual/predicted command counts.
18. `    ax.set_title(column); ax.tick_params(axis='x',rotation=25)` — Indicate the tested system and improve label readability.
19. `    stop_mask=test_results.teacher=='STOP'` — Isolate examples where the teacher expects STOP.
20. `    stop_recall=(pred[stop_mask]=='STOP').mean()` — Calculate recall for the STOP reference class.
21. `    critical_errors=((test_results.teacher=='STOP')&(pred=='FORWARD')).sum()` — Count critical STOP-to-FORWARD disagreements.
22. `    stats.append([column,(pred==test_results.teacher).mean(),stop_recall,critical_errors])` — Store overall agreement, STOP recall and critical disagreements.
23. `    print(column); print(classification_report(b,pred,labels=labels,zero_division=0))` — Report every reference command's classification metrics.
24. `plt.tight_layout(); plt.show()` — Show both confusion matrices.
25. `summary=pd.DataFrame(stats,columns=['variant','test_accuracy','STOP_recall','STOP_to_FORWARD_count'])` — Structure the safety-oriented policy metrics.
26. `print(summary.to_string(index=False))` — Compare the two controller variants using more than overall accuracy.

**What to observe:** A guard can cover explicit invalid or critical inputs without correcting every learned policy error. Quantitative results here are agreement with a synthetic teacher.

## Code cell 6 — Inspect virtual boundary and fault decisions

Use targeted test examples derived independently from the training set. Evaluate raw predictions only on finite valid features and use the guarded path for invalid observations.


```python
challenge=np.array([[14.9,80,75],[15,65,50],[25,39.9,39.9],[25,40,40],[49.9,20,75],[50,5,5],[30,np.nan,65],[np.inf,50,50],[25,-2,50],[0,50,50]],dtype=float)
cases=pd.DataFrame(challenge,columns=['front_cm','left_cm','right_cm'])
cases['valid']=np.isfinite(challenge).all(axis=1)&(challenge>0).all(axis=1)
oracle=[]
for row,is_valid in zip(challenge,cases.valid):
    oracle.append(policy(row) if is_valid else 'STOP')
cases['reference']=oracle
cases['raw']='NOT_RUN'
cases.loc[cases.valid,'raw']=m.predict(challenge[cases.valid.to_numpy()])
cases['guarded']=[guarded(row) for row in challenge]
cases['guard_agreement']=cases.reference==cases.guarded
print(cases.to_string(index=False))
print('Guarded challenge agreement:',cases.guard_agreement.mean())
assert (cases.loc[~cases.valid,'guarded']=='STOP').all()
assert (cases.loc[cases.front_cm<15,'guarded']=='STOP').all()
fig,axes=plt.subplots(1,2,figsize=(10,4))
test_results.teacher.value_counts().reindex(labels,fill_value=0).plot.bar(ax=axes[0],color='steelblue')
test_results.guarded.value_counts().reindex(labels,fill_value=0).plot.bar(ax=axes[1],color='teal')
axes[0].set_title('Teacher command counts'); axes[1].set_title('Guarded command counts')
for ax in axes: ax.set_ylabel('Held-out sample count'); ax.tick_params(axis='x',rotation=25)
plt.tight_layout(); plt.show()
results=test_results.copy()
cases.to_csv(output_dir/'challenge_cases.csv',index=False)
```


### Line-by-line explanation

1. `challenge=np.array([[14.9,80,75],[15,65,50],[25,39.9,39.9],[25,40,40],[49.9,20,75],[50,5,5],[30,np.nan,65],[np.inf,50,50],[25,-2,50],[0,50,50]],dtype=float)` — Define explicit near-boundary and invalid virtual sensor cases.
2. `cases=pd.DataFrame(challenge,columns=['front_cm','left_cm','right_cm'])` — Construct a table of independent challenge inputs.
3. `cases['valid']=np.isfinite(challenge).all(axis=1)&(challenge>0).all(axis=1)` — Require all three distances to be finite and positive.
4. `oracle=[]` — Prepare reference labels for valid and invalid cases.
5. `for row,is_valid in zip(challenge,cases.valid):` — Process every challenge case without pretending invalid inputs have valid distances.
6. `    oracle.append(policy(row) if is_valid else 'STOP')` — Use the teacher policy for valid features and the classroom invalid-input STOP rule otherwise.
7. `cases['reference']=oracle` — Store the stated reference decision.
8. `cases['raw']='NOT_RUN'` — Initialize invalid-case raw predictions as intentionally not executed.
9. `cases.loc[cases.valid,'raw']=m.predict(challenge[cases.valid.to_numpy()])` — Call the learned model only for valid inputs.
10. `cases['guarded']=[guarded(row) for row in challenge]` — Apply the guarded control function to every challenge case.
11. `cases['guard_agreement']=cases.reference==cases.guarded` — Compare guarded actions against the classroom reference.
12. `print(cases.to_string(index=False))` — Inspect exact boundary, tie, fault and critical examples.
13. `print('Guarded challenge agreement:',cases.guard_agreement.mean())` — Calculate agreement on this small targeted set, distinct from random-test accuracy.
14. `assert (cases.loc[~cases.valid,'guarded']=='STOP').all()` — Verify the intended invalid-input behavior on the tested examples.
15. `assert (cases.loc[cases.front_cm<15,'guarded']=='STOP').all()` — Verify the intended guard for critical forward ranges.
16. `fig,axes=plt.subplots(1,2,figsize=(10,4))` — Prepare visual comparison of reference and guarded command distributions.
17. `test_results.teacher.value_counts().reindex(labels,fill_value=0).plot.bar(ax=axes[0],color='steelblue')` — Plot reference command counts on random held-out examples.
18. `test_results.guarded.value_counts().reindex(labels,fill_value=0).plot.bar(ax=axes[1],color='teal')` — Plot guarded output counts on the same examples.
19. `axes[0].set_title('Teacher command counts'); axes[1].set_title('Guarded command counts')` — Identify the command distributions.
20. `for ax in axes: ax.set_ylabel('Held-out sample count'); ax.tick_params(axis='x',rotation=25)` — Set units and readable labels.
21. `plt.tight_layout(); plt.show()` — Display overall command distributions without implying autonomous robot deployment.
22. `results=test_results.copy()` — Use the full held-out results as the principal exported observation table.
23. `cases.to_csv(output_dir/'challenge_cases.csv',index=False)` — Export targeted edge and invalid-input checks separately.

**What to observe:** The targeted cases test guard implementation but do not cover all possible system faults; students should propose further tests and separate hardware validation.

## Code cell 7 — Export observations and reproducibility record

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

The complete program executed sequentially in the local host Python environment and produced 375 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| front_cm | left_cm | right_cm | teacher | raw | guarded | raw_correct | guarded_correct |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 13.55 | 11.74 | 46.96 | STOP | STOP | STOP | True | True |
| 28.73 | 79.65 | 31.5 | LEFT | LEFT | LEFT | True | True |
| 24.97 | 39.96 | 56.73 | RIGHT | RIGHT | RIGHT | True | True |
| 90.55 | 98.7 | 53.58 | FORWARD | FORWARD | FORWARD | True | True |
| 30.39 | 9.603 | 60.7 | RIGHT | RIGHT | RIGHT | True | True |

**Preview of summary.csv**

| variant | test_accuracy | STOP_recall | STOP_to_FORWARD_count |
| --- | --- | --- | --- |
| raw | 0.9813 | 0.9818 | 0 |
| guarded | 0.984 | 1 | 0 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Test scenario | Front / left / right (cm) | Expected policy | Guarded command | Correct? |
| --- | --- | --- | --- | --- |
| Critical | 10 / 80 / 80 |  |  |  |
| Turn candidate | 35 / 80 / 20 |  |  |  |
| Invalid | missing / 50 / 50 |  |  |  |
| Clear path | 70 / 30 / 30 |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Record raw and guarded accuracy and identify the highest confusion-matrix off-diagonal count.
2. Test invalid and critical readings; explain what the guard covers and what it does not.
3. Discuss why synthetic labels and accuracy do not establish real-world safety.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Train trees with depths 2, 5 and 10 on the same labeled training data. Evaluate baseline accuracy, STOP recall, false-FORWARD count and node count; apply the deterministic override and compare raw versus guarded confusion matrices. Choose a model using a safety-oriented criterion.
2. Generate independent boundary and adversarial test samples around 15, 40 and 50 cm, plus invalid sensor cases. Compare teacher policy, raw predictions on valid samples and guarded predictions on all inputs. Document misclassifications, design an improved guard and state remaining limitations.

## Advanced viva voce
1. Why can an apparently high overall accuracy conceal critical STOP-to-FORWARD errors?
2. Explain why a shallow tree may approximate diagonal decision boundaries poorly.
3. Why should invalid values be intercepted before calling model.predict?
4. How could unbalanced teacher-policy labels affect evaluation?
5. What data, verification and hardware safeguards are missing from this simulated controller?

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
- Confusion matrix: https://scikit-learn.org/stable/modules/generated/sklearn.metrics.confusion_matrix.html
