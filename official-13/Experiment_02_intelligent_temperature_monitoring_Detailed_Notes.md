# Experiment 02 — Intelligent temperature monitoring

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Monitor temperature using a sensor and make intelligent decisions based on temperature conditions.

## 2. What students will learn
Study event reasons, hysteresis widths, ON duration and switch frequency. Do not equate modeled fan ON duration with energy measured at a real outlet.

## 3. Background theory: Stateful control and edge decisions
A virtual temperature sensor supplies values in °C. An edge policy switches a virtual fan ON at 30 °C or higher and OFF at 27 °C or lower; in between, it preserves the previous state. This hysteresis limits switching near the upper threshold. Missing/invalid readings are flagged instead of treated as measured temperature. This is decision logic, not learned AI or a physical fan.

A threshold engine is deterministic: the same input and previous state always produce the same next state. Hysteresis separates the ON threshold from OFF threshold to reduce repeated switching under oscillation. Missing values must not be interpreted as physical readings. A finite-state rule can include validation, error and recovery states.

**Mathematical interpretation and worked example:** If ON is 30°C and OFF 27°C, the band is 3°C. Starting OFF, readings 29, 30 and 28 produce OFF, ON, ON; at 27 the fan switches OFF. ON duration is number of ON samples times the virtual sample interval; switch count means state changes, not samples.

**Operational flow:**  
```text
Virtual temperature → finite/range check → threshold and previous state → virtual fan → event log and plots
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
1. For an initially OFF fan, calculate its state after each reading 28, 30, 29, 27, 29, 31. Explain which values require remembering the previous state.
2. Compare an ON threshold at 30 °C with a separate OFF threshold at 27 °C. Quantify the hysteresis width and explain the effect of increasing it.
3. Why is a missing reading not equivalent to 0 °C? Design a finite-state transition table including an invalid-reading state.
4. Assume samples arrive every 2 s and the fan switches ON only after three consecutive readings ≥30 °C. Derive the confirmation delay from the first qualifying reading.
5. Propose a method for selecting a threshold to balance thermal response and unnecessary switching. Specify two measurable simulation metrics.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_02_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_02_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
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
temp = np.array([25,28,30,31,29,28,27,26,np.nan,32,29,27])
on, off = 30, 27
fan = False
states = []
```


### Line-by-line explanation

1. `import numpy as np` — Use NumPy to represent and validate temperature readings.
2. `import matplotlib.pyplot as plt` — Import plotting functions for the temperature and state traces.
3. `temp = np.array([25,28,30,31,29,28,27,26,np.nan,32,29,27])` — Define a reproducible virtual sensor sequence including a missing sample.
4. `on, off = 30, 27` — Set separate ON and OFF temperatures in degrees Celsius.
5. `fan = False` — Assume the fan starts in the OFF state.
6. `states = []` — Prepare a list for the output state at every time step.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `for i,t in enumerate(temp):` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
for i,t in enumerate(temp):
    if not np.isfinite(t):
        print(i,'SENSOR ERROR: hold previous state')
    elif t >= on:
        fan = True
    elif t <= off:
        fan = False
    states.append(int(fan))
    print(i,t,'ON' if fan else 'OFF')
plt.plot(temp,'o-',label='temperature (°C)')
plt.axhline(on,ls='--',label='ON threshold')
```


### Line-by-line explanation

1. `for i,t in enumerate(temp):` — Read each simulated sample with its index.
2. `    if not np.isfinite(t):` — Check for a missing or non-finite measurement.
3. `        print(i,'SENSOR ERROR: hold previous state')` — Flag the error without inventing a temperature.
4. `    elif t >= on:` — Test whether the high threshold is reached.
5. `        fan = True` — Switch the virtual fan on.
6. `    elif t <= off:` — Test whether the lower threshold is reached.
7. `        fan = False` — Switch the virtual fan off.
8. `    states.append(int(fan))` — Record ON as 1 and OFF as 0.
9. `    print(i,t,'ON' if fan else 'OFF')` — Show the input and edge decision.
10. `plt.plot(temp,'o-',label='temperature (°C)')` — Plot the virtual temperature trace.
11. `plt.axhline(on,ls='--',label='ON threshold')` — Display the upper threshold.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Baseline implementation — step 3

Run this baseline block in order. It starts with `plt.axhline(off,ls=':',label='OFF threshold')` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
plt.axhline(off,ls=':',label='OFF threshold')
plt.legend(); plt.xlabel('sample'); plt.show()
plt.step(range(len(states)),states,where='post')
plt.yticks([0,1],['OFF','ON']); plt.show()
```


### Line-by-line explanation

1. `plt.axhline(off,ls=':',label='OFF threshold')` — Display the lower threshold.
2. `plt.legend(); plt.xlabel('sample'); plt.show()` — Label and display the sensor plot.
3. `plt.step(range(len(states)),states,where='post')` — Visualize the virtual actuator state.
4. `plt.yticks([0,1],['OFF','ON']); plt.show()` — Mark the binary states and show the plot.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 5 — Build a longer temperature signal and an explicit controller

A true-length synthetic trace combines a periodic trend, Gaussian noise and deliberate invalid readings. The controller records both status and switch events.


```python
samples = 90
sample_period_s = 2.0
sample_index = np.arange(samples)
time_s = sample_index * sample_period_s
temp_rng = np.random.default_rng(42)
true_temp = 28.5 + 3.0 * np.sin(2*np.pi*sample_index/45)
readings = true_temp + temp_rng.normal(0, 0.7, samples)
readings[[18,19,58]] = np.nan
readings[36] = np.inf
def simulate_controller(signal, on_threshold, off_threshold):
    if off_threshold > on_threshold:
        raise ValueError('OFF threshold must not exceed ON threshold')
    state, history = False, []
    for index, value in enumerate(signal):
        previous = state
        valid = np.isfinite(value) and -40 <= value <= 100
        if valid and value >= on_threshold:
            state = True
        elif valid and value <= off_threshold:
            state = False
        reason = ('fault: held' if not valid else ('threshold crossing' if state!=previous else 'state retained'))
        history.append([index, index*sample_period_s, value, valid, state, state!=previous, reason])
    return pd.DataFrame(history, columns=['sample','time_s','temperature_C','valid','fan_on','switched','reason'])
results = simulate_controller(readings, 30, 27)
print(results.head(12).to_string(index=False))
print(results.loc[~results.valid].to_string(index=False))
assert len(results)==samples
```


### Line-by-line explanation

1. `samples = 90` — Choose the number of virtual observations.
2. `sample_period_s = 2.0` — Define the simulated sampling interval in seconds.
3. `sample_index = np.arange(samples)` — Generate sample indices from zero to 89.
4. `time_s = sample_index * sample_period_s` — Convert indices to virtual timestamps.
5. `temp_rng = np.random.default_rng(42)` — Fix a seed for the synthetic noise.
6. `true_temp = 28.5 + 3.0 * np.sin(2*np.pi*sample_index/45)` — Create an ideal temperature trend with two approximate cycles.
7. `readings = true_temp + temp_rng.normal(0, 0.7, samples)` — Add realistic-looking but entirely simulated measurement jitter.
8. `readings[[18,19,58]] = np.nan` — Inject missing observations for fault testing.
9. `readings[36] = np.inf` — Add an explicitly non-finite reading.
10. `def simulate_controller(signal, on_threshold, off_threshold):` — Create a reusable hysteresis controller with adjustable thresholds.
11. `    if off_threshold > on_threshold:` — Detect an inconsistent band configuration.
12. `        raise ValueError('OFF threshold must not exceed ON threshold')` — Stop early rather than silently applying ambiguous rules.
13. `    state, history = False, []` — Start with the fan OFF and an empty event record.
14. `    for index, value in enumerate(signal):` — Process readings in chronological order.
15. `        previous = state` — Preserve the previous state to detect switching.
16. `        valid = np.isfinite(value) and -40 <= value <= 100` — Apply a classroom plausibility range plus finite-value checks.
17. `        if valid and value >= on_threshold:` — Test a valid reading against the upper threshold.
18. `            state = True` — Switch the virtual fan ON.
19. `        elif valid and value <= off_threshold:` — Test the lower threshold only if the upper condition was not met.
20. `            state = False` — Switch the virtual fan OFF.
21. `        reason = ('fault: held' if not valid else ('threshold crossing' if state!=previous else 'state retained'))` — Preserve the reason for each state decision.
22. `        history.append([index, index*sample_period_s, value, valid, state, state!=previous, reason])` — Store one row per observation with the switch flag.
23. `    return pd.DataFrame(history, columns=['sample','time_s','temperature_C','valid','fan_on','switched','reason'])` — Return a structured virtual controller log.
24. `results = simulate_controller(readings, 30, 27)` — Apply the main hysteresis policy to the longer trace.
25. `print(results.head(12).to_string(index=False))` — Inspect initial state transitions.
26. `print(results.loc[~results.valid].to_string(index=False))` — Show invalid samples and the held-state decision.
27. `assert len(results)==samples` — Check that no sample was silently dropped.

**What to observe:** The controller returns an observation even for faulty readings. Holding the previous output is a classroom choice, not a validated fail-safe rule.

## Code cell 6 — Compare controller settings and interpret switching behaviour

Investigate different hysteresis widths without changing the input trace. Compute switching and ON-duration metrics and display the response.


```python
trial_settings = [(30,27),(30,29),(31,26)]
summary_rows = []
traces = []
for high, low in trial_settings:
    log = simulate_controller(readings, high, low)
    switches = int(log.switched.sum())
    on_time = log.fan_on.sum() * sample_period_s
    label = f'{high}/{low} C'
    summary_rows.append([label,high-low,switches,on_time,log.valid.mean()])
    traces.append((label,log.fan_on.astype(int)))
summary = pd.DataFrame(summary_rows, columns=['setting','width_C','switches','on_duration_s','valid_fraction'])
print(summary.to_string(index=False))
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
axes[0].plot(time_s,true_temp,'--',label='Underlying synthetic trend')
axes[0].plot(time_s,np.where(np.isfinite(readings),readings,np.nan),'.-',label='Virtual sensor')
axes[0].axhline(30,color='red',ls=':',label='ON 30 C')
axes[0].axhline(27,color='green',ls=':',label='OFF 27 C')
axes[0].set_ylabel('Temperature (°C)'); axes[0].legend()
for label, state in traces:
    axes[1].step(time_s,state,where='post',label=label,alpha=0.75)
axes[1].set(yticks=[0,1],yticklabels=['OFF','ON'],xlabel='Virtual time (s)',ylabel='Fan')
axes[1].legend(); plt.tight_layout(); plt.show()
```


### Line-by-line explanation

1. `trial_settings = [(30,27),(30,29),(31,26)]` — Define three classroom hysteresis settings for comparison.
2. `summary_rows = []` — Store comparative metrics one policy at a time.
3. `traces = []` — Collect the state traces for a combined chart.
4. `for high, low in trial_settings:` — Iterate over upper/lower threshold combinations.
5. `    log = simulate_controller(readings, high, low)` — Run each setting using exactly the same sensor observations.
6. `    switches = int(log.switched.sum())` — Count how many times the virtual fan changes state.
7. `    on_time = log.fan_on.sum() * sample_period_s` — Estimate discrete ON duration in simulated seconds.
8. `    label = f'{high}/{low} C'` — Name the setting using its ON/OFF thresholds.
9. `    summary_rows.append([label,high-low,switches,on_time,log.valid.mean()])` — Record width, switching count, duration and valid fraction.
10. `    traces.append((label,log.fan_on.astype(int)))` — Retain a numeric 0/1 state series for plotting.
11. `summary = pd.DataFrame(summary_rows, columns=['setting','width_C','switches','on_duration_s','valid_fraction'])` — Create a comparison table.
12. `print(summary.to_string(index=False))` — Display policy-level metrics.
13. `fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)` — Align the measurement plot and policy-response plot on the same virtual clock.
14. `axes[0].plot(time_s,true_temp,'--',label='Underlying synthetic trend')` — Display the ideal reference signal.
15. `axes[0].plot(time_s,np.where(np.isfinite(readings),readings,np.nan),'.-',label='Virtual sensor')` — Plot only finite observed values; faulty readings appear as gaps.
16. `axes[0].axhline(30,color='red',ls=':',label='ON 30 C')` — Mark the baseline activation threshold.
17. `axes[0].axhline(27,color='green',ls=':',label='OFF 27 C')` — Mark the baseline deactivation threshold.
18. `axes[0].set_ylabel('Temperature (°C)'); axes[0].legend()` — Add units and a legend.
19. `for label, state in traces:` — Draw each control policy's discrete state.
20. `    axes[1].step(time_s,state,where='post',label=label,alpha=0.75)` — Use step curves to represent piecewise-constant virtual outputs.
21. `axes[1].set(yticks=[0,1],yticklabels=['OFF','ON'],xlabel='Virtual time (s)',ylabel='Fan')` — Convert Boolean values into labeled actuator states.
22. `axes[1].legend(); plt.tight_layout(); plt.show()` — Show the aligned comparison for interpretation.

**What to observe:** Wider hysteresis may suppress rapid switching but can delay state changes. Compare the actual metrics; do not assume the most conservative threshold is automatically optimal.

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

The complete program executed sequentially in the local host Python environment and produced 90 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| sample | time_s | temperature_C | valid | fan_on | switched | reason |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 28.71 | True | False | False | state retained |
| 1 | 2 | 28.19 | True | False | False | state retained |
| 2 | 4 | 29.85 | True | False | False | state retained |
| 3 | 6 | 30.38 | True | True | True | threshold crossing |
| 4 | 8 | 28.72 | True | True | False | state retained |

**Preview of summary.csv**

| setting | width_C | switches | on_duration_s | valid_fraction |
| --- | --- | --- | --- | --- |
| 30/27 C | 3 | 4 | 92 | 0.9556 |
| 30/29 C | 1 | 6 | 68 | 0.9556 |
| 31/26 C | 5 | 4 | 96 | 0.9556 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Sample | Temperature (°C) | Previous state | Decision | Reason |
| --- | --- | --- | --- | --- |
| 2 | 30 |  |  |  |
| 4 | 29 |  |  |  |
| 6 | 27 |  |  |  |
| 8 | missing |  |  |  |
| 9 | 32 |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Identify ON and OFF transitions and count the number of switches.
2. Explain why 29 °C can produce different outcomes at different times.
3. Explain why holding state on missing data is a classroom assumption, not a validated safety policy.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Generate a reproducible 100-sample noisy temperature trace near 30 °C. Compare single-threshold, hysteresis and three-sample debounce controllers using switch counts, ON duration and alert delay. Plot their state sequences and justify the best trade-off.
2. Implement a fault-aware state machine with a timeout after three invalid readings, a chosen fallback state and recovery after two valid readings. Test NaN, infinity, outliers and recovery sequences; explain why the selected fallback cannot certify a physical system.

## Advanced viva voce
1. Why is the order of conditions in the state-update loop important?
2. How would you distinguish sensor noise from a genuine rapid temperature rise?
3. What happens inside the hysteresis band after a missing sample?
4. Why must a debounce policy trade responsiveness for stability?
5. How would you test the controller for boundary values and ensure repeatability?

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
