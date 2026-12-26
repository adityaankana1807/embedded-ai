# Experiment 07 — Virtual DHT11 temperature and humidity monitoring

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Interface a DHT11 sensor with Raspberry Pi and acquire temperature and humidity data for intelligent environmental monitoring.

## 2. What students will learn
Identify invalid gaps, compare raw and smoothed alert behaviour and articulate the limits of the Raspberry Pi/DHT11 emulation.

## 3. Background theory: Environmental sensor emulation and quality control
Emulate the DHT11 data interface as paired temperature (°C) and relative humidity (%) samples with a virtual 2 s interval. A checksum/error flag and plausible ranges determine whether a record is valid. A threshold policy reports HIGH when temperature ≥30 or humidity ≥70. The emulation does not reproduce electrical GPIO timing or a physical DHT11 protocol.

A sensor record carries timestamp, temperature, humidity and status. Validity flags, finite-value tests and plausible ranges must be applied before alerts. The virtual 2-second interval is an educational sampling schedule, not a claim about wire-level protocol behaviour.

**Mathematical interpretation and worked example:** At sample index 7 with 2 s spacing, virtual time is 14 s. A trailing window of three valid observations can suppress high-frequency fluctuations, but may delay alert detection. Valid fraction=valid records/total records.

**Operational flow:**  
```text
Virtual paired samples → validity checks → HIGH/NORMAL/FAULT → trailing statistics → state timeline and CSV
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
1. Given a 2 s virtual sampling interval, compute the timestamp of sample index 7. Calculate the delay of an alert requiring three consecutive high samples.
2. Design a validity predicate for temperature, relative humidity, finite values and checksum status. Clarify which plausible range assumptions you choose.
3. For readings (29,71,valid), (31,45,valid), (24,101,valid) and (30,70,false), derive states using the stated HIGH/FAULT policy.
4. Explain how a three-valid-sample moving average can smooth noise yet delay detection. What must happen if an invalid sample arrives?
5. Distinguish a sampling interval from DHT11 communication timing. Specify which phenomena the Colab emulation omits.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_07_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_07_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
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
t = np.array([25,26,29,30,31,np.nan,28,27])
h = np.array([55,60,71,69,74,65,85,62])
ok = [True,True,True,True,True,False,False,True]
seconds = np.arange(len(t))*2
valid = []
```


### Line-by-line explanation

1. `import numpy as np` — Import array and finite-value checking functions.
2. `import matplotlib.pyplot as plt` — Import plotting functions for the two sensor streams.
3. `t = np.array([25,26,29,30,31,np.nan,28,27])` — Define eight virtual temperature readings in degrees Celsius.
4. `h = np.array([55,60,71,69,74,65,85,62])` — Define the paired relative humidity values in percent.
5. `ok = [True,True,True,True,True,False,False,True]` — Simulate status flags from the sensor acquisition layer.
6. `seconds = np.arange(len(t))*2` — Create a virtual time axis spaced by two seconds.
7. `valid = []` — Store accepted records for a later quality calculation.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `for sec,temp,rh,flag in zip(seconds,t,h,ok):` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
for sec,temp,rh,flag in zip(seconds,t,h,ok):
    good = flag and np.isfinite(temp) and np.isfinite(rh) and 0<=rh<=100
    valid.append(good)
    state = 'FAULT' if not good else ('HIGH' if temp>=30 or rh>=70 else 'NORMAL')
    print(sec,temp,rh,flag,state)
print('valid fraction',np.mean(valid))
fig,ax = plt.subplots(2,1,sharex=True)
ax[0].plot(seconds,np.where(valid,t,np.nan),'o-')
ax[0].set_ylabel('temperature (°C)')
ax[1].plot(seconds,np.where(valid,h,np.nan),'o-')
ax[1].set_ylabel('humidity (%)'); ax[1].set_xlabel('virtual time (s)')
```


### Line-by-line explanation

1. `for sec,temp,rh,flag in zip(seconds,t,h,ok):` — Read simulated samples and validity flags together.
2. `    good = flag and np.isfinite(temp) and np.isfinite(rh) and 0<=rh<=100` — Reject flagged, missing or physically impossible humidity data.
3. `    valid.append(good)` — Record whether the acquisition passed validation.
4. `    state = 'FAULT' if not good else ('HIGH' if temp>=30 or rh>=70 else 'NORMAL')` — Apply a classroom environmental threshold only to valid data.
5. `    print(sec,temp,rh,flag,state)` — Print virtual time, environmental readings and decision.
6. `print('valid fraction',np.mean(valid))` — Compute the proportion of usable sensor records.
7. `fig,ax = plt.subplots(2,1,sharex=True)` — Create separate charts to avoid mixing temperature and humidity units.
8. `ax[0].plot(seconds,np.where(valid,t,np.nan),'o-')` — Plot accepted temperatures, leaving gaps at faults.
9. `ax[0].set_ylabel('temperature (°C)')` — Label the first chart.
10. `ax[1].plot(seconds,np.where(valid,h,np.nan),'o-')` — Plot accepted humidity readings.
11. `ax[1].set_ylabel('humidity (%)'); ax[1].set_xlabel('virtual time (s)')` — Label units and virtual time.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Baseline implementation — step 3

Run this baseline block in order. It starts with `plt.tight_layout(); plt.show()` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
plt.tight_layout(); plt.show()
```


### Line-by-line explanation

1. `plt.tight_layout(); plt.show()` — Display both sensor traces.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 5 — Model a longer virtual DHT11 acquisition stream

Create paired synthetic temperature and relative humidity at a virtual two-second interval. Inject independent sensor flags, missing samples and impossible humidity values.


```python
dht_rng=np.random.default_rng(31)
n=60
virtual_seconds=np.arange(n)*2.0
temperature=27+3*np.sin(np.arange(n)/9)+dht_rng.normal(0,.35,n)
humidity=65+12*np.cos(np.arange(n)/11)+dht_rng.normal(0,1.8,n)
checksum_ok=np.ones(n,dtype=bool)
checksum_ok[[8,25,41]]=False
temperature[[13,39]]=np.nan
humidity[[16,38]]=[-4,108]
records=pd.DataFrame({'time_s':virtual_seconds,'temperature_C':temperature,'humidity_pct':humidity,'status_ok':checksum_ok})
records['finite']=np.isfinite(records.temperature_C)&np.isfinite(records.humidity_pct)
records['rh_plausible']=records.humidity_pct.between(0,100,inclusive='both')
records['temp_plausible']=records.temperature_C.between(0,50,inclusive='both')
records['valid']=records.status_ok & records.finite & records.rh_plausible & records.temp_plausible
records['state']=np.where(~records.valid,'FAULT',np.where((records.temperature_C>=30)|(records.humidity_pct>=70),'HIGH','NORMAL'))
records['clean_temperature']=records.temperature_C.where(records.valid)
records['clean_humidity']=records.humidity_pct.where(records.valid)
print(records.head(10).round(2).to_string(index=False))
print(records.loc[~records.valid,['time_s','temperature_C','humidity_pct','status_ok','state']].to_string(index=False))
```


### Line-by-line explanation

1. `dht_rng=np.random.default_rng(31)` — Seed a dedicated sensor simulator.
2. `n=60` — Define an acquisition run of 60 virtual observations.
3. `virtual_seconds=np.arange(n)*2.0` — Use the instructor-assumed 2-second virtual sample interval.
4. `temperature=27+3*np.sin(np.arange(n)/9)+dht_rng.normal(0,.35,n)` — Create slowly varying synthetic temperatures with noise.
5. `humidity=65+12*np.cos(np.arange(n)/11)+dht_rng.normal(0,1.8,n)` — Generate a related but independently noisy RH series.
6. `checksum_ok=np.ones(n,dtype=bool)` — Assume each record has a successful emulated status initially.
7. `checksum_ok[[8,25,41]]=False` — Inject simulated checksum/status failures.
8. `temperature[[13,39]]=np.nan` — Inject missing virtual temperature samples.
9. `humidity[[16,38]]=[-4,108]` — Insert impossible RH values for validation.
10. `records=pd.DataFrame({'time_s':virtual_seconds,'temperature_C':temperature,'humidity_pct':humidity,'status_ok':checksum_ok})` — Keep original sensor observations and emulated status flag together.
11. `records['finite']=np.isfinite(records.temperature_C)&np.isfinite(records.humidity_pct)` — Validate both measured fields are finite.
12. `records['rh_plausible']=records.humidity_pct.between(0,100,inclusive='both')` — Check that relative humidity lies in the physical percentage interval.
13. `records['temp_plausible']=records.temperature_C.between(0,50,inclusive='both')` — Use an explicitly assumed classroom temperature range, not a device specification.
14. `records['valid']=records.status_ok & records.finite & records.rh_plausible & records.temp_plausible` — Combine the required quality predicates.
15. `records['state']=np.where(~records.valid,'FAULT',np.where((records.temperature_C>=30)|(records.humidity_pct>=70),'HIGH','NORMAL'))` — Evaluate alerts only after sensor validity.
16. `records['clean_temperature']=records.temperature_C.where(records.valid)` — Preserve invalid values as NaN in the cleaned temperature series.
17. `records['clean_humidity']=records.humidity_pct.where(records.valid)` — Preserve invalid records as gaps in the cleaned humidity series.
18. `print(records.head(10).round(2).to_string(index=False))` — Review virtual sample records before summarizing.
19. `print(records.loc[~records.valid,['time_s','temperature_C','humidity_pct','status_ok','state']].to_string(index=False))` — Inspect fault records and their classifications.

**What to observe:** A FAULT decision is separate from a HIGH environmental alert; these observations do not represent real GPIO transactions.

## Code cell 6 — Engineering quality checks, smoothing and time-aligned visualization

Track invalid data fraction and smooth valid observations without replacing faults with zero. Compare raw and rolling-window output, keeping gap positions explicit.


```python
results=records.copy()
results['rolling_temp']=results.clean_temperature.rolling(window=3,min_periods=2).mean().where(results.valid)
results['rolling_rh']=results.clean_humidity.rolling(window=3,min_periods=2).mean().where(results.valid)
ready=results.valid & results.rolling_temp.notna() & results.rolling_rh.notna()
results['smoothed_state']=np.where(~ready,'FAULT_OR_WARMUP',np.where((results.rolling_temp>=30)|(results.rolling_rh>=70),'HIGH','NORMAL'))
summary=pd.DataFrame({'quantity':['samples','valid samples','invalid samples','raw high','smoothed high'],'count':[len(results),results.valid.sum(),(~results.valid).sum(),(results.state=='HIGH').sum(),(results.smoothed_state=='HIGH').sum()]})
print(summary.to_string(index=False))
print('Valid fraction:',results.valid.mean())
fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)
axes[0].plot(virtual_seconds,results.clean_temperature,'.-',label='Valid temperature')
axes[0].plot(virtual_seconds,results.rolling_temp,'--',label='Rolling mean')
axes[0].axhline(30,color='red',ls=':'); axes[0].set_ylabel('Temperature (°C)'); axes[0].legend()
axes[1].plot(virtual_seconds,results.clean_humidity,'.-',label='Valid RH')
axes[1].plot(virtual_seconds,results.rolling_rh,'--',label='Rolling mean')
axes[1].axhline(70,color='red',ls=':'); axes[1].set_ylabel('RH (%)'); axes[1].legend()
state_positions={'FAULT':0,'NORMAL':1,'HIGH':2}
axes[2].step(virtual_seconds,results.state.map(state_positions),where='post')
axes[2].set(yticks=[0,1,2],yticklabels=['FAULT','NORMAL','HIGH'],xlabel='Virtual time (s)')
plt.tight_layout(); plt.show()
```


### Line-by-line explanation

1. `results=records.copy()` — Preserve the acquired data table as the basis for all later outputs.
2. `results['rolling_temp']=results.clean_temperature.rolling(window=3,min_periods=2).mean().where(results.valid)` — Compute a trailing temperature mean requiring two valid values and suppress current faults.
3. `results['rolling_rh']=results.clean_humidity.rolling(window=3,min_periods=2).mean().where(results.valid)` — Smooth humidity with the same trailing window.
4. `ready=results.valid & results.rolling_temp.notna() & results.rolling_rh.notna()` — Identify records with valid input and an available smoothed prediction.
5. `results['smoothed_state']=np.where(~ready,'FAULT_OR_WARMUP',np.where((results.rolling_temp>=30)|(results.rolling_rh>=70),'HIGH','NORMAL'))` — Derive a filtered alert while distinguishing missing or insufficient data.
6. `summary=pd.DataFrame({'quantity':['samples','valid samples','invalid samples','raw high','smoothed high'],'count':[len(results),results.valid.sum(),(~results.valid).sum(),(results.state=='HIGH').sum(),(results.smoothed_state=='HIGH').sum()]})` — Summarize acquisition quality and alert counts.
7. `print(summary.to_string(index=False))` — Inspect data quality before interpreting alerts.
8. `print('Valid fraction:',results.valid.mean())` — Compute the fraction of valid acquisition records.
9. `fig,axes=plt.subplots(3,1,figsize=(10,8),sharex=True)` — Create shared-time plots with separate physical units.
10. `axes[0].plot(virtual_seconds,results.clean_temperature,'.-',label='Valid temperature')` — Draw clean temperature with gaps for faults.
11. `axes[0].plot(virtual_seconds,results.rolling_temp,'--',label='Rolling mean')` — Overlay the smoothed temperature curve.
12. `axes[0].axhline(30,color='red',ls=':'); axes[0].set_ylabel('Temperature (°C)'); axes[0].legend()` — Mark the temperature alert threshold and units.
13. `axes[1].plot(virtual_seconds,results.clean_humidity,'.-',label='Valid RH')` — Draw valid relative humidity.
14. `axes[1].plot(virtual_seconds,results.rolling_rh,'--',label='Rolling mean')` — Overlay filtered relative humidity.
15. `axes[1].axhline(70,color='red',ls=':'); axes[1].set_ylabel('RH (%)'); axes[1].legend()` — Mark the humidity threshold.
16. `state_positions={'FAULT':0,'NORMAL':1,'HIGH':2}` — Encode environmental states solely for a categorical timeline.
17. `axes[2].step(virtual_seconds,results.state.map(state_positions),where='post')` — Display the chronological raw state sequence.
18. `axes[2].set(yticks=[0,1,2],yticklabels=['FAULT','NORMAL','HIGH'],xlabel='Virtual time (s)')` — Retain categorical state labels.
19. `plt.tight_layout(); plt.show()` — Show acquisition, smoothing and alert timelines together.

**What to observe:** Rolling averages reduce fluctuations but may delay threshold crossings; compare the raw and smoothed counts and check how warm-up and faults were treated.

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

The complete program executed sequentially in the local host Python environment and produced 60 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| time_s | temperature_C | humidity_pct | status_ok | finite | rh_plausible | temp_plausible | valid |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 26.86 | 77.2 | True | True | True | True | True |
| 2 | 27.43 | 76.34 | True | True | True | True | True |
| 4 | 27.87 | 76.84 | True | True | True | True | True |
| 6 | 27.64 | 75.8 | True | True | True | True | True |
| 8 | 28.56 | 77.32 | True | True | True | True | True |

**Preview of summary.csv**

| quantity | count |
| --- | --- |
| samples | 60 |
| valid samples | 53 |
| invalid samples | 7 |
| raw high | 16 |
| smoothed high | 13 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Time (s) | Temp (°C) | RH (%) | Valid? | Decision |
| --- | --- | --- | --- | --- |
| 0 | 25 | 55 |  |  |
| 4 | 29 | 71 |  |  |
| 6 | 30 | 69 |  |  |
| 10 | missing | 65 |  |  |
| 12 | 28 | 85 |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Calculate the valid-record fraction.
2. Identify threshold-triggered alerts and distinguish them from faults.
3. Explain how virtual time differs from measuring GPIO or DHT11 timing.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Create a 50-sample reproducible stream with temperature spikes, RH outliers, missing values and checksum failures. Implement quality filtering, moving averages and consecutive-sample alerts; compare raw and filtered alerts, invalid fraction and detection delay.
2. Design and simulate a fault-recovery policy that flags stale data after three invalid samples and requires two valid samples to recover. Plot temperature and RH with invalid gaps and annotate state changes; justify the recovery logic.

## Advanced viva voce
1. Why should invalid samples not be silently replaced by zero?
2. How does dropping versus interpolating unavailable readings change alert behavior?
3. Why is the OR condition for HIGH evaluated only after data validity?
4. What additional timing, wiring and protocol checks are required for an actual DHT11?
5. How would you detect a stuck sensor even when every sample is in range?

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
