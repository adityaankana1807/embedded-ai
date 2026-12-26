# Experiment 12 — Real-time model response and deadline assessment

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Measure the response time of an AI model and check whether it satisfies real-time processing requirements.

## 2. What students will learn
Analyze tail latency and miss fractions under reproducible modeled bursts. Compare measured host inference separately from assumed overhead.

## 3. Background theory: Real-time delay distribution and deadline misses
Measure host-side single-sample inference duration using perf_counter, then add explicitly simulated acquisition/queue/output delays. Response time = measured inference + assumed overhead. For a classroom deadline D=10 ms, count response times > D as deadline misses. Report median, p95 and maximum; a finite experiment with zero misses cannot prove a hard real-time guarantee.

Response includes acquisition, queueing, inference and output; the notebook measures only host model inference and models other components. A deadline D defines a strict miss when response>D; slack=D−response. A hard real-time guarantee requires stronger evidence than observed timing distributions.

**Mathematical interpretation and worked example:** If estimated response is 8.5 ms and D=10 ms, slack=1.5 ms. If response=11.5 ms, slack=−1.5 ms and the observation is a miss. CDF F(t) estimates the fraction of observations finishing by time t; no sampled misses do not prove absence of all future misses.

**Operational flow:**  
```text
Train → host single-sample timing → modeled acquisition/queue/output → response + slack → tail and deadline audit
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
1. Given response components 0.7 ms inference, 2 ms sensing, 5 ms queue and 1 ms output, calculate end-to-end response and slack against a 10 ms deadline.
2. For responses 4, 7, 10, 12 and 15 ms, calculate the miss rate with a strict response >10 ms criterion. Explain the exact-deadline case.
3. Differentiate hard, firm and soft real-time requirements. Explain why an observed finite maximum is not a proven worst-case bound.
4. Describe how simulated queue delay and measured host inference can be combined without falsely claiming whole-system hardware measurements.
5. Design an experiment to distinguish median latency, p95, maximum and jitter under rare bursts. State how the same trace should be used for different deadlines.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_12_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_12_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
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
X,y = make_classification(n_samples=800,n_features=6,n_informative=4,n_redundant=0,random_state=7)
A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)
m = DecisionTreeClassifier(max_depth=4,random_state=7).fit(A,a)
m.predict(B[:1])
measured = []
```


### Line-by-line explanation

1. `import time, numpy as np` — Import an elapsed-time clock and array utilities.
2. `from sklearn.datasets import make_classification` — Generate labelled synthetic input records.
3. `from sklearn.model_selection import train_test_split` — Isolate a test set.
4. `from sklearn.tree import DecisionTreeClassifier` — Import a small classifier.
5. `X,y = make_classification(n_samples=800,n_features=6,n_informative=4,n_redundant=0,random_state=7)` — Generate synthetic input features and labels.
6. `A,B,a,b = train_test_split(X,y,test_size=.25,random_state=7,stratify=y)` — Use 600 training and 200 held-out examples.
7. `m = DecisionTreeClassifier(max_depth=4,random_state=7).fit(A,a)` — Train a compact decision tree.
8. `m.predict(B[:1])` — Warm up single-record prediction before timing.
9. `measured = []` — Prepare a list for measured host inference time.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `for row in B:` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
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
```


### Line-by-line explanation

1. `for row in B:` — Process one feature vector per response.
2. `    t = time.perf_counter()` — Capture the beginning of prediction.
3. `    m.predict(row[None,:])` — Predict for one row with a batch dimension.
4. `    measured.append((time.perf_counter()-t)*1000)` — Calculate elapsed inference milliseconds.
5. `rng = np.random.default_rng(7)` — Fix seed for reproducible modeled overhead.
6. `overhead = rng.uniform(2,12,len(measured))` — Model acquisition, queue and actuator delays in milliseconds.
7. `response = np.array(measured)+overhead` — Combine measured host inference and explicitly simulated delays.
8. `deadline = 10.0` — Set the assumed real-time deadline in milliseconds.
9. `miss = response>deadline` — Identify modeled response times exceeding the deadline.
10. `print('inference median ms',np.median(measured))` — Report measured host-side inference median separately.
11. `print('modeled response median/p95/max',np.median(response),np.percentile(response,95),max(response))` — Summarize the mixed measured-and-modeled response distribution.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Baseline implementation — step 3

Run this baseline block in order. It starts with `print('misses',miss.sum(),'of',len(miss),'rate',miss.mean())` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
print('misses',miss.sum(),'of',len(miss),'rate',miss.mean())
```


### Line-by-line explanation

1. `print('misses',miss.sum(),'of',len(miss),'rate',miss.mean())` — Report deadline miss count and proportion.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 5 — Separate measured host inference and modeled overhead

Extend the basic response calculation with an explicit component model. Use the already measured host single-sample timing trace and simulate sensing, queue and output delays independently.


```python
timing_rng=np.random.default_rng(12)
host_inference=np.asarray(measured,dtype=float)
n=len(host_inference)
acquire=timing_rng.uniform(.8,2.0,n)
queue=timing_rng.uniform(.5,5.5,n)
output=timing_rng.uniform(.2,.8,n)
modeled_overhead=acquire+queue+output
estimated_response=host_inference+modeled_overhead
deadline_ms=10.0
slack=deadline_ms-estimated_response
results=pd.DataFrame({'sample':np.arange(n),'host_inference_ms':host_inference,'assumed_acquire_ms':acquire,'assumed_queue_ms':queue,'assumed_output_ms':output,'modeled_overhead_ms':modeled_overhead,'estimated_response_ms':estimated_response,'deadline_ms':deadline_ms,'slack_ms':slack})
results['deadline_miss']=results.estimated_response_ms>deadline_ms
print(results.head(8).round(3).to_string(index=False))
assert np.allclose(results.estimated_response_ms,results.host_inference_ms+results.modeled_overhead_ms)
```


### Line-by-line explanation

1. `timing_rng=np.random.default_rng(12)` — Seed the hypothetical system-delay generator.
2. `host_inference=np.asarray(measured,dtype=float)` — Convert the measured Colab inference trace to a numeric vector in milliseconds.
3. `n=len(host_inference)` — Derive the number of response observations from the measured trace.
4. `acquire=timing_rng.uniform(.8,2.0,n)` — Assume variable sensor-acquisition delays in ms.
5. `queue=timing_rng.uniform(.5,5.5,n)` — Assume variable queueing delays in ms.
6. `output=timing_rng.uniform(.2,.8,n)` — Assume a separately modeled output-processing duration.
7. `modeled_overhead=acquire+queue+output` — Sum hypothetical overhead components.
8. `estimated_response=host_inference+modeled_overhead` — Form a mixed observed-plus-modeled response-time trace.
9. `deadline_ms=10.0` — Set a classroom response deadline.
10. `slack=deadline_ms-estimated_response` — Compute remaining time after estimated response.
11. `results=pd.DataFrame({'sample':np.arange(n),'host_inference_ms':host_inference,'assumed_acquire_ms':acquire,'assumed_queue_ms':queue,'assumed_output_ms':output,'modeled_overhead_ms':modeled_overhead,'estimated_response_ms':estimated_response,'deadline_ms':deadline_ms,'slack_ms':slack})` — Store the actual host measurement and each explicit modeled component separately.
12. `results['deadline_miss']=results.estimated_response_ms>deadline_ms` — Mark a strict deadline miss; equality is on time.
13. `print(results.head(8).round(3).to_string(index=False))` — Inspect component units and deadline labeling.
14. `assert np.allclose(results.estimated_response_ms,results.host_inference_ms+results.modeled_overhead_ms)` — Verify the response-time accounting identity.

**What to observe:** The measured and modeled components are deliberately separated, and the estimated end-to-end result is not a hardware measurement.

## Code cell 6 — Measure tails, slack and effect of modeled delay bursts

Compare the baseline response with an alternate queue trace that includes infrequent added delay. Report latency distributions and miss rates, then plot the empirical CDF.


```python
burst_queue=queue.copy()
burst_queue[::25]+=18.0
burst_response=host_inference+acquire+burst_queue+output
results['burst_queue_ms']=burst_queue
results['burst_response_ms']=burst_response
results['burst_miss']=burst_response>deadline_ms
metric_rows=[]
for name,series in [('base',estimated_response),('bursts',burst_response)]:
    metric_rows.append([name,len(series),np.median(series),np.percentile(series,95),np.max(series),np.std(series),np.mean(series>deadline_ms),np.min(deadline_ms-series)])
summary=pd.DataFrame(metric_rows,columns=['scenario','samples','median_ms','p95_ms','observed_max_ms','std_ms','miss_fraction','min_slack_ms'])
print(summary.round(4).to_string(index=False))
fig,axes=plt.subplots(2,1,figsize=(10,7))
axes[0].plot(results['sample'],estimated_response,label='Baseline estimate')
axes[0].plot(results['sample'],burst_response,label='Modeled bursts',alpha=.7)
axes[0].axhline(deadline_ms,color='red',ls='--',label='Deadline')
axes[0].set(xlabel='Sample',ylabel='Estimated response (ms)'); axes[0].legend()
for name,series in [('base',estimated_response),('bursts',burst_response)]:
    sorted_values=np.sort(series)
    fractions=np.arange(1,len(series)+1)/len(series)
    axes[1].step(sorted_values,fractions,where='post',label=name)
axes[1].axvline(deadline_ms,color='red',ls='--')
axes[1].set(xlabel='Estimated response (ms)',ylabel='Empirical completion fraction'); axes[1].legend()
plt.tight_layout(); plt.show()
print('Observed deadline misses:',int(results.deadline_miss.sum()),'versus',int(results.burst_miss.sum()))
```


### Line-by-line explanation

1. `burst_queue=queue.copy()` — Copy the baseline assumed queue delay so other terms stay identical.
2. `burst_queue[::25]+=18.0` — Add an assumed 18 ms burst to every 25th observation.
3. `burst_response=host_inference+acquire+burst_queue+output` — Recompute estimated response with the altered queue only.
4. `results['burst_queue_ms']=burst_queue` — Record the alternate modeled queue values.
5. `results['burst_response_ms']=burst_response` — Record the altered estimated response.
6. `results['burst_miss']=burst_response>deadline_ms` — Evaluate the same deadline for both scenarios.
7. `metric_rows=[]` — Prepare trace-level latency and deadline metrics.
8. `for name,series in [('base',estimated_response),('bursts',burst_response)]:` — Compare the two estimated response distributions.
9. `    metric_rows.append([name,len(series),np.median(series),np.percentile(series,95),np.max(series),np.std(series),np.mean(series>deadline_ms),np.min(deadline_ms-series)])` — Store median, p95, observed maximum, standard deviation, miss fraction and worst observed slack.
10. `summary=pd.DataFrame(metric_rows,columns=['scenario','samples','median_ms','p95_ms','observed_max_ms','std_ms','miss_fraction','min_slack_ms'])` — Form a quantitative tail-latency and deadline summary.
11. `print(summary.round(4).to_string(index=False))` — Compare rare delay effects using multiple statistics.
12. `fig,axes=plt.subplots(2,1,figsize=(10,7))` — Make a response timeline and empirical distribution plot.
13. `axes[0].plot(results['sample'],estimated_response,label='Baseline estimate')` — Plot the baseline estimated response sequence.
14. `axes[0].plot(results['sample'],burst_response,label='Modeled bursts',alpha=.7)` — Show the rare queue delays.
15. `axes[0].axhline(deadline_ms,color='red',ls='--',label='Deadline')` — Mark the assumed deadline.
16. `axes[0].set(xlabel='Sample',ylabel='Estimated response (ms)'); axes[0].legend()` — Label the mixed observed/modeled response timeline.
17. `for name,series in [('base',estimated_response),('bursts',burst_response)]:` — Draw both empirical CDF curves.
18. `    sorted_values=np.sort(series)` — Sort response estimates in ascending order.
19. `    fractions=np.arange(1,len(series)+1)/len(series)` — Compute the empirical fraction completing by each response value.
20. `    axes[1].step(sorted_values,fractions,where='post',label=name)` — Graph completion fraction as a function of elapsed time.
21. `axes[1].axvline(deadline_ms,color='red',ls='--')` — Show the deadline location within the empirical CDF.
22. `axes[1].set(xlabel='Estimated response (ms)',ylabel='Empirical completion fraction'); axes[1].legend()` — Identify axes without inferring a formal probabilistic bound.
23. `plt.tight_layout(); plt.show()` — Display both analyses.
24. `print('Observed deadline misses:',int(results.deadline_miss.sum()),'versus',int(results.burst_miss.sum()))` — Report actual counts from the mixed modeled traces.

**What to observe:** Compare median and maximum alongside p95. A rare modeled burst can strongly affect deadline misses even when central tendencies change little.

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

The complete program executed sequentially in the local host Python environment and produced 200 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| sample | host_inference_ms | assumed_acquire_ms | assumed_queue_ms | assumed_output_ms | modeled_overhead_ms | estimated_response_ms | deadline_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.115 | 1.101 | 2.16 | 0.6811 | 3.942 | 4.057 | 10 |
| 1 | 0.09026 | 1.936 | 1.495 | 0.5257 | 3.957 | 4.047 | 10 |
| 2 | 0.04586 | 1.027 | 1.798 | 0.7845 | 3.609 | 3.655 | 10 |
| 3 | 0.03912 | 1.015 | 5.191 | 0.7931 | 6.999 | 7.038 | 10 |
| 4 | 0.03604 | 1.22 | 2.894 | 0.2088 | 4.323 | 4.359 | 10 |

**Preview of summary.csv**

| scenario | samples | median_ms | p95_ms | observed_max_ms | std_ms | miss_fraction | min_slack_ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| base | 200 | 5.133 | 7.312 | 8.094 | 1.573 | 0 | 1.906 |
| bursts | 200 | 5.29 | 7.423 | 26.09 | 4.033 | 0.04 | -16.09 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Metric | Measured or modeled? | Value | Unit |
| --- | --- | --- | --- |
| Inference median | Measured host |  | ms |
| Response median | Mixed |  | ms |
| Response p95 | Mixed |  | ms |
| Response max | Mixed |  | ms |
| Deadline misses | Mixed |  | count |
| Miss rate | Mixed |  | fraction |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Compute missed-deadline percentage and decide whether this sampled workload meets the 10 ms criterion.
2. Explain why p95, maximum and miss-rate carry different information.
3. Name at least three hardware or OS effects missing from this mixed simulation.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Evaluate deadline values of 5, 10, 15 and 20 ms on identical response traces. Introduce reproducible queue-delay bursts and compare median, p95, maximum and miss rate; plot miss rate versus deadline and explain which metric detects rare bursts.
2. Compare two compact model depths and two modeled queue policies (uniform delay versus periodic bursts), keeping the test split reproducible. Calculate slack distributions, missed deadlines and accuracy; justify a configuration for a stated soft real-time objective.

## Advanced viva voce
1. Why can a model with lower median inference latency have a higher deadline-miss rate?
2. What does slack mean and how can negative slack be interpreted?
3. Why must measured inference and simulated overhead be reported separately?
4. How can rare delays be hidden by the median or p95?
5. What analysis is still required to argue a hard real-time guarantee?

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
