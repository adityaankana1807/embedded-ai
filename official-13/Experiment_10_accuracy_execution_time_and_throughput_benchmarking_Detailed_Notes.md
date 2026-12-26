# Experiment 10 — Accuracy, execution time and throughput benchmarking

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Evaluate the performance of a Machine Learning model by measuring prediction accuracy, execution time and throughput in an embedded AI application.

## 2. What students will learn
Analyze model quality and different batch sizes separately. Use host-side timings only; avoid presenting one run as embedded-platform capacity.

## 3. Background theory: Accuracy, latency and throughput
Train a decision tree on generated classification data. Accuracy = correct / evaluated; batch latency = elapsed prediction seconds ×1000; throughput = number of processed predictions / elapsed seconds. Use warm-up, repeated measurements, identical test samples and a high resolution monotonic clock. Measure only host-side inference (not acquisition, preprocessing or networking).

Accuracy assesses correctness; latency measures duration; throughput measures completed samples per unit time. A batch incurs invocation overhead once, so average work per sample may improve even while a request's batch latency increases. A fair benchmark uses the same test data, warm-ups, repeated observations and units.

**Mathematical interpretation and worked example:** For 32 samples predicted in 2 ms, throughput=32/0.002=16,000 samples/s. Average per-sample service cost is 0.0625 ms; that is not the waiting/response time of a batch member. p95 is the empirical 95th percentile, while maximum is the largest finite observed sample.

**Operational flow:**  
```text
Synthetic dataset → trained compact model → fixed test set → warm-up and timed repetitions → aggregate metrics → trade-off plots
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
1. A model processes 64 samples in 4 ms and 1 sample in 0.12 ms. Calculate throughput in both cases and per-sample average latency; explain why the first batch may not satisfy an individual deadline.
2. For 400 test samples with 32 errors, calculate accuracy. Explain why accuracy alone can fail on an imbalanced workload.
3. Design a benchmark with train/test isolation, warm-up, repeated timings and consistent batch size. List three sources of measurement variation.
4. Compare median, p95 and maximum latency as indicators of responsiveness. Which statistic captures tail behavior and why?
5. Explain why inference-only throughput is not end-to-end system throughput when sensing, preprocessing or network stages are involved.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_10_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_10_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
12. `output_dir.mkdir(parents=True,exist_ok=True)` — Create output folder if necessary; reruns reuse it.
13. `print('Python:',sys.version.split()[0],'NumPy:',np.__version__,'pandas:',pd.__version__,'scikit-learn:',sklearn.__version__)` — Report package versions for reproducible student records.
14. `print('Runtime output folder:',output_dir)` — Display where generated CSV and model files will be written.
15. `pd.set_option('display.max_columns',20)` — Allow informative observation tables without hiding too many columns.

**What to observe:** Check Python and library versions and note the output directory.

## Code cell 2 — Baseline implementation — step 1

Run this baseline block in order. It starts with `import time, numpy as np` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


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
```


### Line-by-line explanation

1. `import time, numpy as np` — Import a performance clock and numerical statistics.
2. `from sklearn.datasets import make_classification` — Import a reproducible synthetic dataset generator.
3. `from sklearn.model_selection import train_test_split` — Import the train/test split.
4. `from sklearn.tree import DecisionTreeClassifier` — Import a lightweight tree classifier.
5. `X,y = make_classification(n_samples=1600,n_features=8,n_informative=5,random_state=7)` — Make labelled synthetic eight-feature records.
6. `A,B,a,b = train_test_split(X,y,test_size=.25,stratify=y,random_state=7)` — Reserve 400 test samples.
7. `m = DecisionTreeClassifier(max_depth=5,random_state=7).fit(A,a)` — Train one compact model.
8. `p = m.predict(B)` — Predict the test set and warm the inference path.
9. `print('accuracy',np.mean(p==b))` — Compute accuracy on the complete held-out test set.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `for batch in [1,16,64,400]:` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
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


### Line-by-line explanation

1. `for batch in [1,16,64,400]:` — Evaluate multiple prediction batch sizes.
2. `    m.predict(B[:batch])` — Warm up this specific batch shape.
3. `    times = []` — Initialize latency measurements for the current batch size.
4. `    for _ in range(30):` — Execute 30 repeated predictions of the same batch.
5. `        start = time.perf_counter()` — Capture the start reading of the clock.
6. `        m.predict(B[:batch])` — Run inference for this many test records.
7. `        times.append(time.perf_counter()-start)` — Record inference-only wall elapsed time in seconds.
8. `    med = np.median(times)` — Calculate median batch latency.
9. `    print(batch,'median ms',med*1000,'p95 ms',np.percentile(times,95)*1000,'samples/s',batch/med)` — Display median, tail latency and throughput based on median elapsed time.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Construct a repeatable benchmark function

A robust measurement protocol separates warm-up, actual elapsed timing, batch size, repeated measurements and independent accuracy. Model input is already generated on the host, so sensing is not included.


```python
from sklearn.metrics import accuracy_score,balanced_accuracy_score
def benchmark(model,test_features,batch_size,repeats=40,warmups=5):
    if not 1<=batch_size<=len(test_features):
        raise ValueError('Batch size outside test set')
    batch_data=test_features[:batch_size]
    for _ in range(warmups):
        model.predict(batch_data)
    rows=[]
    for repeat in range(repeats):
        tick=time.perf_counter_ns()
        predicted=model.predict(batch_data)
        elapsed_ns=time.perf_counter_ns()-tick
        rows.append([repeat,batch_size,elapsed_ns/1e6,batch_size/(elapsed_ns/1e9)])
    return pd.DataFrame(rows,columns=['repeat','batch','batch_ms','samples_per_second'])
models=[('depth 3',DecisionTreeClassifier(max_depth=3,random_state=7)),('depth 5',DecisionTreeClassifier(max_depth=5,random_state=7)),('depth 9',DecisionTreeClassifier(max_depth=9,random_state=7))]
all_timings=[]
accuracy_rows=[]
for name,estimator in models:
    estimator.fit(A,a)
    preds=estimator.predict(B)
    accuracy_rows.append([name,accuracy_score(b,preds),balanced_accuracy_score(b,preds),estimator.tree_.node_count])
    for batch_size in [1,8,32,128]:
        timing=benchmark(estimator,B,batch_size)
        timing['model']=name
        all_timings.append(timing)
results=pd.concat(all_timings,ignore_index=True)
quality=pd.DataFrame(accuracy_rows,columns=['model','accuracy','balanced_accuracy','nodes'])
print(quality.to_string(index=False))
print(results.head().round(4).to_string(index=False))
```


### Line-by-line explanation

1. `from sklearn.metrics import accuracy_score,balanced_accuracy_score` — Import two complementary classification metrics.
2. `def benchmark(model,test_features,batch_size,repeats=40,warmups=5):` — Define a timing helper with adjustable batch and repeat counts.
3. `    if not 1<=batch_size<=len(test_features):` — Validate that the requested batch exists in the test set.
4. `        raise ValueError('Batch size outside test set')` — Reject invalid measurement configurations.
5. `    batch_data=test_features[:batch_size]` — Reuse the exact same held-out batch for every timed inference.
6. `    for _ in range(warmups):` — Run several unmeasured warm-up predictions.
7. `        model.predict(batch_data)` — Initialize the inference path outside the measured loop.
8. `    rows=[]` — Prepare one record per timed repeat.
9. `    for repeat in range(repeats):` — Execute the controlled measurement sequence.
10. `        tick=time.perf_counter_ns()` — Capture the monotonic high-resolution start time in nanoseconds.
11. `        predicted=model.predict(batch_data)` — Run one batch prediction with no training in the timed region.
12. `        elapsed_ns=time.perf_counter_ns()-tick` — Calculate elapsed clock ticks.
13. `        rows.append([repeat,batch_size,elapsed_ns/1e6,batch_size/(elapsed_ns/1e9)])` — Record batch duration in ms and processed samples per second.
14. `    return pd.DataFrame(rows,columns=['repeat','batch','batch_ms','samples_per_second'])` — Return timing observations rather than only their averages.
15. `models=[('depth 3',DecisionTreeClassifier(max_depth=3,random_state=7)),('depth 5',DecisionTreeClassifier(max_depth=5,random_state=7)),('depth 9',DecisionTreeClassifier(max_depth=9,random_state=7))]` — Define a controlled model-complexity comparison.
16. `all_timings=[]` — Store benchmark logs from every model and batch setting.
17. `accuracy_rows=[]` — Store accuracy and basic model complexity separately.
18. `for name,estimator in models:` — Evaluate each depth setting with the same split.
19. `    estimator.fit(A,a)` — Train outside the timed region on identical training data.
20. `    preds=estimator.predict(B)` — Compute full-held-out predictions once per model.
21. `    accuracy_rows.append([name,accuracy_score(b,preds),balanced_accuracy_score(b,preds),estimator.tree_.node_count])` — Record accuracy, balanced accuracy and actual tree size.
22. `    for batch_size in [1,8,32,128]:` — Sweep four inference batch sizes.
23. `        timing=benchmark(estimator,B,batch_size)` — Measure the individual benchmark repeat values with fixed warm-up.
24. `        timing['model']=name` — Attach the tested depth label to every timing row.
25. `        all_timings.append(timing)` — Retain the batch log for aggregation.
26. `results=pd.concat(all_timings,ignore_index=True)` — Combine all 480 independent timed calls.
27. `quality=pd.DataFrame(accuracy_rows,columns=['model','accuracy','balanced_accuracy','nodes'])` — Build a model-quality comparison table.
28. `print(quality.to_string(index=False))` — Display accuracy and size before comparing performance.
29. `print(results.head().round(4).to_string(index=False))` — Inspect individual measured timings instead of hiding variability.

**What to observe:** All measurements are host-side. The number of predictions per batch, timing repeats and model quality remain independently visible.

## Code cell 5 — Compute latency percentiles, throughput and visualization

Aggregate repeat records and plot the measured trade-offs. Average per-example service time inside a batch is not the individual response time including queueing.


```python
summary=results.groupby(['model','batch'],as_index=False).agg(median_batch_ms=('batch_ms','median'),p95_batch_ms=('batch_ms',lambda x:np.percentile(x,95)),max_batch_ms=('batch_ms','max'),median_samples_s=('samples_per_second','median'))
summary['mean_service_ms_per_sample']=summary.median_batch_ms/summary.batch
summary=summary.merge(quality,on='model',how='left')
print(summary.round(4).to_string(index=False))
fig,axes=plt.subplots(1,2,figsize=(11,4))
for model_name,group in summary.groupby('model'):
    axes[0].plot(group.batch,group.p95_batch_ms,'o-',label=model_name)
    axes[1].plot(group.batch,group.median_samples_s,'o-',label=model_name)
axes[0].set(xscale='log',xlabel='Batch size',ylabel='p95 host batch latency (ms)')
axes[1].set(xscale='log',xlabel='Batch size',ylabel='Median throughput (samples/s)')
for ax in axes: ax.legend(); ax.grid(alpha=.2)
plt.tight_layout(); plt.show()
single=summary[summary.batch==1].copy()
print(single[['model','accuracy','p95_batch_ms','nodes']].round(4).to_string(index=False))
print('Largest observed host batch latency (ms):',results.batch_ms.max())
```


### Line-by-line explanation

1. `summary=results.groupby(['model','batch'],as_index=False).agg(median_batch_ms=('batch_ms','median'),p95_batch_ms=('batch_ms',lambda x:np.percentile(x,95)),max_batch_ms=('batch_ms','max'),median_samples_s=('samples_per_second','median'))` — Group timings by configuration and calculate latency and throughput statistics.
2. `summary['mean_service_ms_per_sample']=summary.median_batch_ms/summary.batch` — Divide batch median by batch size as an average service-cost proxy, not end-to-end latency.
3. `summary=summary.merge(quality,on='model',how='left')` — Add independently measured model quality and node count to the timing table.
4. `print(summary.round(4).to_string(index=False))` — Display all metrics with explicit units.
5. `fig,axes=plt.subplots(1,2,figsize=(11,4))` — Allocate latency and throughput plots.
6. `for model_name,group in summary.groupby('model'):` — Compare the curve for each model depth.
7. `    axes[0].plot(group.batch,group.p95_batch_ms,'o-',label=model_name)` — Plot tail batch latency as batch size changes.
8. `    axes[1].plot(group.batch,group.median_samples_s,'o-',label=model_name)` — Plot median processing rate in samples per second.
9. `axes[0].set(xscale='log',xlabel='Batch size',ylabel='p95 host batch latency (ms)')` — Use a logarithmic batch-size axis for readability.
10. `axes[1].set(xscale='log',xlabel='Batch size',ylabel='Median throughput (samples/s)')` — Label the throughput curve with its correct unit.
11. `for ax in axes: ax.legend(); ax.grid(alpha=.2)` — Add legends and subtle chart gridlines.
12. `plt.tight_layout(); plt.show()` — Display the benchmark trade-offs.
13. `single=summary[summary.batch==1].copy()` — Isolate single-example predictions from batch requests.
14. `print(single[['model','accuracy','p95_batch_ms','nodes']].round(4).to_string(index=False))` — Examine accuracy and tail latency for an individual inference.
15. `print('Largest observed host batch latency (ms):',results.batch_ms.max())` — Report a finite observed maximum, without claiming a formal worst-case bound.

**What to observe:** Discuss why the fastest throughput setting may differ from the smallest p95 latency setting. Rerunning the host benchmark may yield different times.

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

The complete program executed sequentially in the local host Python environment and produced 480 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| repeat | batch | batch_ms | samples_per_second | model |
| --- | --- | --- | --- | --- |
| 0 | 1 | 0.03296 | 3.034e+04 | depth 3 |
| 1 | 1 | 0.03257 | 3.07e+04 | depth 3 |
| 2 | 1 | 0.03123 | 3.202e+04 | depth 3 |
| 3 | 1 | 0.03046 | 3.283e+04 | depth 3 |
| 4 | 1 | 0.0301 | 3.323e+04 | depth 3 |

**Preview of summary.csv**

| model | batch | median_batch_ms | p95_batch_ms | max_batch_ms | median_samples_s | mean_service_ms_per_sample | accuracy | balanced_accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| depth 3 | 1 | 0.02934 | 0.08013 | 0.3699 | 3.408e+04 | 0.02934 | 0.83 | 0.83 |
| depth 3 | 8 | 0.02888 | 0.03246 | 0.0571 | 2.77e+05 | 0.00361 | 0.83 | 0.83 |
| depth 3 | 32 | 0.0294 | 0.09079 | 0.1968 | 1.088e+06 | 0.0009188 | 0.83 | 0.83 |
| depth 3 | 128 | 0.03077 | 0.06746 | 0.1198 | 4.159e+06 | 0.0002404 | 0.83 | 0.83 |
| depth 5 | 1 | 0.03036 | 0.138 | 0.4055 | 3.294e+04 | 0.03036 | 0.83 | 0.83 |
| depth 5 | 8 | 0.02865 | 0.0439 | 0.07285 | 2.792e+05 | 0.003581 | 0.83 | 0.83 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Batch size | Accuracy (full test) | Median ms | p95 ms | Samples/s |
| --- | --- | --- | --- | --- |
| 1 |  |  |  |  |
| 16 |  |  |  |  |
| 64 |  |  |  |  |
| 400 |  |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Verify the throughput equation using one measured row.
2. Compare single-sample latency and larger-batch throughput.
3. Explain variability and why Colab timing is not Raspberry Pi timing.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Benchmark decision trees at depths 2, 5 and 8 and batch sizes 1, 16, 64 and 400 on the same test split. Record accuracy, median/p95 latency and throughput with at least 30 repeats. Plot accuracy–latency and batch-size–throughput trade-offs; select a configuration under a stated deadline.
2. Add explicitly simulated per-batch acquisition and preprocessing overhead. Compare inference-only and end-to-end throughput for different batch sizes and repeat counts. Identify the bottleneck under each modeled overhead and explain why results are not physical-device benchmarks.

## Advanced viva voce
1. How do batching and fixed invocation overhead affect apparent throughput?
2. Why should a warmed model and a common test set be used in all trials?
3. What does a high p95 with low median indicate?
4. Why is total runtime or model training time not the same as inference latency?
5. How do concurrent workloads and clock behavior affect benchmark reproducibility?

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
