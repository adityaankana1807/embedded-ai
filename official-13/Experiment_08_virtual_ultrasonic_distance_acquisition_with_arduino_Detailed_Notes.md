# Experiment 08 — Virtual ultrasonic distance acquisition with Arduino

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Configure an ultrasonic sensor with Arduino and acquire distance measurements for intelligent obstacle detection.

## 2. What students will learn
Trace units from m/s to cm/µs, identify missing echoes, calculate errors against simulated ground truth and compare threshold decisions.

## 3. Background theory: Round-trip acoustic ranging and error analysis
A trigger/echo sensor measures elapsed round-trip acoustic travel time. At an assumed sound speed of 343 m/s, d(cm) = pulse duration (µs) × 0.0343 / 2. The divisor two accounts for outward and return travel. Virtual pulse durations replace Arduino timer reads; missing echoes are marked invalid. Constant sound speed and ideal echoes simplify the model.

An ultrasonic transducer estimates target range from acoustic time-of-flight. The pulse represents travel to and from the target. Echo timeouts, multipath and propagation-speed errors are different failure sources. All pulses in this notebook are synthetic, not read from Arduino GPIO.

**Mathematical interpretation and worked example:** d(cm)=t(µs)×343×100/(10⁶×2). An ideal 2000 µs echo gives 34.3 cm at the assumed speed. MAE averages absolute error, RMSE squares large errors before averaging and square-rooting. Median filtering can suppress isolated outliers but also delay fast changes.

**Operational flow:**  
```text
True virtual range → calculated pulse → injected jitter/faults → range conversion and validity → raw/filtered state → errors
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
1. Derive d = ct/2 and calculate distances for 1100 µs and 3000 µs at 343 m/s. Show unit conversion.
2. The obstacle boundary is 25 cm. Compute the corresponding echo time in microseconds and explain the decision at the exact boundary.
3. For an actual echo produced at 331 m/s but converted using 343 m/s, derive the percentage distance error. How could it affect a threshold decision?
4. Design a validity filter for timeout, zero, negative, NaN and a chosen maximum pulse duration. Explain why a timeout must not be reported as CLEAR.
5. Compare three-point mean and median filtering for echoes [1400, 1450, 9000] µs. Calculate both estimates and discuss outlier robustness.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_08_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_08_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
12. `output_dir.mkdir(parents=True,exist_ok=True)` — Create output folder if necessary; reruns reuse it.
13. `print('Python:',sys.version.split()[0],'NumPy:',np.__version__,'pandas:',pd.__version__,'scikit-learn:',sklearn.__version__)` — Report package versions for reproducible student records.
14. `print('Runtime output folder:',output_dir)` — Display where generated CSV and model files will be written.
15. `pd.set_option('display.max_columns',20)` — Allow informative observation tables without hiding too many columns.

**What to observe:** Check Python and library versions and note the output directory.

## Code cell 2 — Baseline implementation — step 1

Run this baseline block in order. It starts with `import numpy as np` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
import numpy as np
import matplotlib.pyplot as plt
echo = np.array([6000,3000,1500,1100,500,np.nan,0])
speed = 0.0343
valid = np.isfinite(echo) & (echo>0)
dist = np.where(valid,echo*speed/2,np.nan)
for i,(pulse,d) in enumerate(zip(echo,dist)):
    cmd = 'FAULT' if not np.isfinite(d) else ('OBSTACLE' if d<25 else 'CLEAR')
    print(i,pulse,round(d,2),cmd)
plt.plot(dist,'o-',label='virtual range')
plt.axhline(25,ls='--',label='obstacle boundary')
```


### Line-by-line explanation

1. `import numpy as np` — Import math and arrays to emulate pulse data.
2. `import matplotlib.pyplot as plt` — Import plotting functions.
3. `echo = np.array([6000,3000,1500,1100,500,np.nan,0])` — Create virtual echo durations in microseconds, with two invalid values.
4. `speed = 0.0343` — Convert the assumed 343 m/s sound speed into cm per microsecond.
5. `valid = np.isfinite(echo) & (echo>0)` — Accept only finite, positive pulse durations.
6. `dist = np.where(valid,echo*speed/2,np.nan)` — Apply the round-trip distance formula to valid echoes.
7. `for i,(pulse,d) in enumerate(zip(echo,dist)):` — Iterate through paired pulse and converted distance readings.
8. `    cmd = 'FAULT' if not np.isfinite(d) else ('OBSTACLE' if d<25 else 'CLEAR')` — Flag invalid readings and classify valid distances using a 25 cm threshold.
9. `    print(i,pulse,round(d,2),cmd)` — Print duration, distance rounded to two decimals and obstacle state.
10. `plt.plot(dist,'o-',label='virtual range')` — Display calculated range by sample.
11. `plt.axhline(25,ls='--',label='obstacle boundary')` — Show the threshold for an obstacle.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `plt.xlabel('sample'); plt.ylabel('distance (cm)')` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
plt.xlabel('sample'); plt.ylabel('distance (cm)')
plt.legend(); plt.show()
```


### Line-by-line explanation

1. `plt.xlabel('sample'); plt.ylabel('distance (cm)')` — Label the chart and measurement units.
2. `plt.legend(); plt.show()` — Display the distance plot.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Simulate known distances and round-trip echo timing

Start from known virtual target ranges. Generate ideal pulses using an assumed sound speed, then inject noise and timeouts. This allows quantitative comparison against ground truth.


```python
range_rng=np.random.default_rng(83)
n=75
times_s=np.arange(n)*.1
true_cm=np.interp(np.arange(n),[0,20,40,60,74],[100,35,12,45,90])
sound_m_s=343.0
sound_cm_us=sound_m_s*100/1e6
ideal_us=2*true_cm/sound_cm_us
observed_us=ideal_us+range_rng.normal(0,95,n)
observed_us[[11,51]]=np.nan
observed_us[30]+=1600
observed_us[60]=-10
def convert_echo(pulses, speed=343, max_us=25000):
    pulses=np.asarray(pulses,dtype=float)
    valid=np.isfinite(pulses)&(pulses>0)&(pulses<=max_us)
    factor=speed*100/1e6
    distance=np.where(valid,pulses*factor/2,np.nan)
    return distance,valid
estimated_cm,valid_echo=convert_echo(observed_us)
results=pd.DataFrame({'time_s':times_s,'true_cm':true_cm,'ideal_echo_us':ideal_us,'observed_echo_us':observed_us,'valid':valid_echo,'estimated_cm':estimated_cm})
results['error_cm']=results.estimated_cm-results.true_cm
print(results.head(10).round(2).to_string(index=False))
```


### Line-by-line explanation

1. `range_rng=np.random.default_rng(83)` — Seed the simulated ranging signal.
2. `n=75` — Choose 75 virtual pulse measurements.
3. `times_s=np.arange(n)*.1` — Assume a virtual 100 ms observation period.
4. `true_cm=np.interp(np.arange(n),[0,20,40,60,74],[100,35,12,45,90])` — Define an approach-and-retreat trajectory in centimeters.
5. `sound_m_s=343.0` — Set one classroom propagation speed in meters per second.
6. `sound_cm_us=sound_m_s*100/1e6` — Convert meters per second into centimeters per microsecond.
7. `ideal_us=2*true_cm/sound_cm_us` — Derive ideal round-trip echo duration in microseconds.
8. `observed_us=ideal_us+range_rng.normal(0,95,n)` — Add synthetic pulse timing noise.
9. `observed_us[[11,51]]=np.nan` — Emulate lost echoes/timeouts.
10. `observed_us[30]+=1600` — Inject a multipath-like synthetic pulse outlier.
11. `observed_us[60]=-10` — Inject one invalid pulse duration.
12. `def convert_echo(pulses, speed=343, max_us=25000):` — Define a converter with explicit speed and classroom timeout limit.
13. `    pulses=np.asarray(pulses,dtype=float)` — Convert incoming values to numeric floating-point array.
14. `    valid=np.isfinite(pulses)&(pulses>0)&(pulses<=max_us)` — Reject missing, non-positive and over-timeout pulses.
15. `    factor=speed*100/1e6` — Convert the selected propagation speed into cm per microsecond.
16. `    distance=np.where(valid,pulses*factor/2,np.nan)` — Apply the round-trip formula only where the validity predicate passes.
17. `    return distance,valid` — Return both estimated range and validity for downstream analysis.
18. `estimated_cm,valid_echo=convert_echo(observed_us)` — Process the virtual echo stream using the baseline sound-speed assumption.
19. `results=pd.DataFrame({'time_s':times_s,'true_cm':true_cm,'ideal_echo_us':ideal_us,'observed_echo_us':observed_us,'valid':valid_echo,'estimated_cm':estimated_cm})` — Align actual hypothetical distances with generated and converted pulses.
20. `results['error_cm']=results.estimated_cm-results.true_cm` — Compute signed distance errors against the synthetic oracle.
21. `print(results.head(10).round(2).to_string(index=False))` — Inspect geometry, timing and conversion units.

**What to observe:** Valid range errors reflect generated noise or outliers. A missing echo is a fault, not a zero-distance or CLEAR reading.

## Code cell 5 — Compare raw and rolling median ranging

Use a three-sample rolling median as one example of suppressing outliers. Preserve timeout flags and compute quantitative errors and threshold decision agreement.


```python
results['median_cm']=results.estimated_cm.rolling(3,min_periods=2).median().where(results.valid)
def obstacle_state(distance):
    return np.where(~np.isfinite(distance),'FAULT',np.where(distance<25,'OBSTACLE','CLEAR'))
results['reference']=obstacle_state(results.true_cm)
results['raw_state']=obstacle_state(results.estimated_cm)
results['median_state']=obstacle_state(results.median_cm)
metric_rows=[]
for column,state_col in [('estimated_cm','raw_state'),('median_cm','median_state')]:
    usable=np.isfinite(results[column])
    errors=results.loc[usable,column]-results.loc[usable,'true_cm']
    false_clear=((results.reference=='OBSTACLE')&(results[state_col]=='CLEAR')).sum()
    metric_rows.append([column,usable.sum(),abs(errors).mean(),np.sqrt(np.mean(errors**2)),(results[state_col]==results.reference).mean(),false_clear])
summary=pd.DataFrame(metric_rows,columns=['method','usable','MAE_cm','RMSE_cm','agreement_all','false_clear'])
print(summary.round(3).to_string(index=False))
fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
axes[0].plot(times_s,true_cm,'--',label='Virtual true range')
axes[0].plot(times_s,results.estimated_cm,'.-',label='Raw conversion')
axes[0].plot(times_s,results.median_cm,label='Trailing median')
axes[0].axhline(25,color='red',ls=':',label='Obstacle threshold')
axes[0].set_ylabel('Distance (cm)'); axes[0].legend()
axes[1].plot(times_s,results.error_cm,label='Raw error')
axes[1].plot(times_s,results.median_cm-results.true_cm,label='Median error')
axes[1].axhline(0,color='gray',ls=':'); axes[1].set(xlabel='Virtual time (s)',ylabel='Error (cm)')
axes[1].legend(); plt.tight_layout(); plt.show()
```


### Line-by-line explanation

1. `results['median_cm']=results.estimated_cm.rolling(3,min_periods=2).median().where(results.valid)` — Calculate a causal trailing median while preserving current invalid readings.
2. `def obstacle_state(distance):` — Define a vectorized threshold decision for range estimates.
3. `    return np.where(~np.isfinite(distance),'FAULT',np.where(distance<25,'OBSTACLE','CLEAR'))` — Mark non-finite values as faults and classify finite ranges.
4. `results['reference']=obstacle_state(results.true_cm)` — Compute the reference state from known simulated distances.
5. `results['raw_state']=obstacle_state(results.estimated_cm)` — Classify the original range estimates.
6. `results['median_state']=obstacle_state(results.median_cm)` — Classify the filtered range estimates including warm-up faults.
7. `metric_rows=[]` — Prepare separate performance records for raw and filtered range.
8. `for column,state_col in [('estimated_cm','raw_state'),('median_cm','median_state')]:` — Evaluate each signal-processing method using the same oracle.
9. `    usable=np.isfinite(results[column])` — Exclude missing estimates from numeric error metrics only.
10. `    errors=results.loc[usable,column]-results.loc[usable,'true_cm']` — Calculate errors for usable measurements.
11. `    false_clear=((results.reference=='OBSTACLE')&(results[state_col]=='CLEAR')).sum()` — Count decisions declaring a known obstacle clear.
12. `    metric_rows.append([column,usable.sum(),abs(errors).mean(),np.sqrt(np.mean(errors**2)),(results[state_col]==results.reference).mean(),false_clear])` — Report usable count, MAE, RMSE, overall decision agreement and false-clear count.
13. `summary=pd.DataFrame(metric_rows,columns=['method','usable','MAE_cm','RMSE_cm','agreement_all','false_clear'])` — Construct a comparable evaluation table.
14. `print(summary.round(3).to_string(index=False))` — Review error and decision measures together.
15. `fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)` — Create synchronized distance and error plots.
16. `axes[0].plot(times_s,true_cm,'--',label='Virtual true range')` — Show the known synthetic target movement.
17. `axes[0].plot(times_s,results.estimated_cm,'.-',label='Raw conversion')` — Show range estimates including the artificial outlier.
18. `axes[0].plot(times_s,results.median_cm,label='Trailing median')` — Show the filtered range.
19. `axes[0].axhline(25,color='red',ls=':',label='Obstacle threshold')` — Mark the decision boundary.
20. `axes[0].set_ylabel('Distance (cm)'); axes[0].legend()` — Add distance units.
21. `axes[1].plot(times_s,results.error_cm,label='Raw error')` — Plot the signed raw measurement error.
22. `axes[1].plot(times_s,results.median_cm-results.true_cm,label='Median error')` — Plot signed error after filtering.
23. `axes[1].axhline(0,color='gray',ls=':'); axes[1].set(xlabel='Virtual time (s)',ylabel='Error (cm)')` — Add zero reference and axes.
24. `axes[1].legend(); plt.tight_layout(); plt.show()` — Display plots for qualitative inspection.

**What to observe:** Compare actual errors, false-clear counts and delay. A trailing median can introduce lag during rapid approach even when it improves isolated outlier rejection.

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

The complete program executed sequentially in the local host Python environment and produced 75 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| time_s | true_cm | ideal_echo_us | observed_echo_us | valid | estimated_cm | error_cm | median_cm |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 100 | 5831 | 5692 | True | 97.61 | -2.39 | missing |
| 0.1 | 96.75 | 5641 | 5602 | True | 96.07 | -0.6837 | 96.84 |
| 0.2 | 93.5 | 5452 | 5448 | True | 93.43 | -0.0661 | 96.07 |
| 0.3 | 90.25 | 5262 | 5300 | True | 90.89 | 0.64 | 93.43 |
| 0.4 | 87 | 5073 | 4975 | True | 85.31 | -1.686 | 90.89 |

**Preview of summary.csv**

| method | usable | MAE_cm | RMSE_cm | agreement_all | false_clear |
| --- | --- | --- | --- | --- | --- |
| estimated_cm | 72 | 1.647 | 3.646 | 0.9333 | 1 |
| median_cm | 71 | 2.283 | 2.73 | 0.9067 | 2 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Pulse (µs) | Calculated distance (cm) | Valid? | Obstacle decision |
| --- | --- | --- | --- |
| 6000 |  |  |  |
| 1500 |  |  |  |
| 1100 |  |  |  |
| 500 |  |  |  |
| missing |  |  |  |
| 0 |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Manually compute the distance from 1500 µs and compare it with the code.
2. Explain why a timeout must not be converted into a valid zero-distance reading.
3. Discuss one assumption made by the virtual echo model.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Simulate echoes for a known distance sequence at sound speeds 331, 343 and 355 m/s. Compare fixed-speed and speed-corrected conversion using mean absolute error and threshold decision agreement; plot estimated versus true distances.
2. Inject reproducible jitter, isolated large outliers and missing echoes near 25 cm. Compare raw, mean-filtered and median-filtered decisions, preserving fault handling. Quantify false-clear count and detection delay.

## Advanced viva voce
1. Why is round-trip travel distance divided by two?
2. How does an assumed speed of sound introduce systematic error?
3. Why can the mean respond more strongly to a spurious echo than the median?
4. What happens if integer truncation replaces floating-point conversion?
5. How would an Arduino hardware experiment measure and validate pulse timing?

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
