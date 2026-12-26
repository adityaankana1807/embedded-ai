# Experiment 11 — Estimated power and energy usage under virtual device profiles

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Examine the power consumption and energy usage of an embedded AI application during model execution using Raspberry Pi / NVIDIA Jetson Nano.

## 2. What students will learn
Report modeled assumptions, infeasible cases and both total and amortized energy. Real hardware energy requires an appropriate measurement instrument and integration of measured voltage/current.

## 3. Background theory: Modeled active and idle energy
Use hypothetical device profiles only, not measured or vendor-rated Raspberry Pi / Jetson power. Power P = V×I in watts, energy E = P×t in joules. For N inferences with assumed latency t per sample, total energy = N×P×t. Estimate energy under active and idle assumptions over a fixed observation window. A real study needs calibrated power instrumentation, device-specific workload and voltage/current traces.

Power is an instantaneous rate of energy use: P=VI in watts. A piecewise constant model calculates E=∑PΔt in joules. A serial workload cannot require more active time than the specified observation window. Profiles are classroom assumptions, not measured or vendor-specified device values.

**Mathematical interpretation and worked example:** With assumed 5 V and 0.4 A active current, P_active=2 W; 0.1 A idle gives 0.5 W. If active time is 3 s and idle 7 s, total modeled E=6+3.5=9.5 J. Energy per inference is total observation-window energy divided by completed inferences.

**Operational flow:**  
```text
Assumed virtual device parameters → active/idle power → feasible workload duration → estimated joules → scenario comparisons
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
1. For a virtual profile at 5 V, active current 0.6 A, idle current 0.2 A, and 100 inferences of 40 ms in a 10 s window, calculate active/idle durations, total joules and joules per inference.
2. Calculate the maximum number of serial inferences that fit a 10 s window at 40 ms and at 15 ms. Explain why infeasible workloads must be rejected.
3. Derive total energy as a function of workload N, active power, idle power, per-sample latency and window duration. Identify the idle-energy term.
4. Explain how a higher-power device might still have lower energy per inference. Give a numerical example using hypothetical powers and latencies.
5. Distinguish TDP, instantaneous power, integrated energy and estimated battery life. Explain what instrumentation would be necessary to measure these.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_11_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_11_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
12. `output_dir.mkdir(parents=True,exist_ok=True)` — Create output folder if necessary; reruns reuse it.
13. `print('Python:',sys.version.split()[0],'NumPy:',np.__version__,'pandas:',pd.__version__,'scikit-learn:',sklearn.__version__)` — Report package versions for reproducible student records.
14. `print('Runtime output folder:',output_dir)` — Display where generated CSV and model files will be written.
15. `pd.set_option('display.max_columns',20)` — Allow informative observation tables without hiding too many columns.

**What to observe:** Check Python and library versions and note the output directory.

## Code cell 2 — Baseline implementation — step 1

Run this baseline block in order. It starts with `import matplotlib.pyplot as plt` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
import matplotlib.pyplot as plt
profiles = [('Pi scenario',5.0,.6,.2,.04),('Jetson scenario',5.0,1.2,.4,.015)]
n, window = 100, 10.0
names, energies = [],[]
```


### Line-by-line explanation

1. `import matplotlib.pyplot as plt` — Import plotting tools to compare modeled energy.
2. `profiles = [('Pi scenario',5.0,.6,.2,.04),('Jetson scenario',5.0,1.2,.4,.015)]` — Define hypothetical names, volts, active amps, idle amps and seconds per inference.
3. `n, window = 100, 10.0` — Assume 100 serial inferences within a ten-second observation window.
4. `names, energies = [],[]` — Prepare data for the comparison chart.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `for name,v,ia,ii,lat in profiles:` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
for name,v,ia,ii,lat in profiles:
    active = n*lat
    if active>window: raise ValueError('Window too short')
    idle = window-active
    pa,pi = v*ia,v*ii
    ea,ei = pa*active,pi*idle
    total = ea+ei
    print(name,'active W',pa,'idle W',pi,'total J',total,'J/inference',total/n)
    names.append(name); energies.append(total)
plt.bar(names,energies)
plt.ylabel('estimated energy (J)'); plt.title('Hypothetical profiles only')
```


### Line-by-line explanation

1. `for name,v,ia,ii,lat in profiles:` — Read the assumptions for each virtual device scenario.
2. `    active = n*lat` — Calculate the total active time for all inferences.
3. `    if active>window: raise ValueError('Window too short')` — Reject an impossible serial workload scenario.
4. `    idle = window-active` — Calculate the remaining idle time.
5. `    pa,pi = v*ia,v*ii` — Convert assumed active and idle currents to power in watts.
6. `    ea,ei = pa*active,pi*idle` — Estimate active and idle energy in joules.
7. `    total = ea+ei` — Add energy across the complete window.
8. `    print(name,'active W',pa,'idle W',pi,'total J',total,'J/inference',total/n)` — Report assumed-model power, window energy and amortized energy per inference.
9. `    names.append(name); energies.append(total)` — Collect scenario names and total energy.
10. `plt.bar(names,energies)` — Plot modeled window energy for each scenario.
11. `plt.ylabel('estimated energy (J)'); plt.title('Hypothetical profiles only')` — Label the chart explicitly as an estimate.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Baseline implementation — step 3

Run this baseline block in order. It starts with `plt.show()` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
plt.show()
```


### Line-by-line explanation

1. `plt.show()` — Display the energy comparison.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 5 — Create an explicit piecewise energy model

The following profiles are entirely hypothetical. Separate active and idle durations, validate serial-workload feasibility, integrate energy over an observation window, and calculate energy per completed inference.


```python
profile_table=pd.DataFrame(profiles,columns=['profile','voltage_V','active_current_A','idle_current_A','inference_s'])
profile_table['active_W']=profile_table.voltage_V*profile_table.active_current_A
profile_table['idle_W']=profile_table.voltage_V*profile_table.idle_current_A
print(profile_table.to_string(index=False))
def estimate_energy(profile, count, window_s):
    if count<0 or window_s<=0:
        raise ValueError('Non-negative workload and positive window required')
    active_s=count*profile.inference_s
    feasible=active_s<=window_s
    idle_s=max(0,window_s-active_s) if feasible else np.nan
    active_j=profile.active_W*active_s if feasible else np.nan
    idle_j=profile.idle_W*idle_s if feasible else np.nan
    total_j=active_j+idle_j
    per_sample_j=total_j/count if feasible and count>0 else np.nan
    return {'profile':profile.profile,'inferences':count,'window_s':window_s,'feasible':feasible,'active_s':active_s,'idle_s':idle_s,'active_J':active_j,'idle_J':idle_j,'total_J':total_j,'J_per_inference':per_sample_j}
baseline_rows=[estimate_energy(row,100,10) for row in profile_table.itertuples(index=False)]
baseline=pd.DataFrame(baseline_rows)
print(baseline.round(4).to_string(index=False))
assert baseline.feasible.all()
```


### Line-by-line explanation

1. `profile_table=pd.DataFrame(profiles,columns=['profile','voltage_V','active_current_A','idle_current_A','inference_s'])` — Turn the original assumed device profiles into a labeled table.
2. `profile_table['active_W']=profile_table.voltage_V*profile_table.active_current_A` — Calculate active power using P=VI.
3. `profile_table['idle_W']=profile_table.voltage_V*profile_table.idle_current_A` — Calculate idle power independently.
4. `print(profile_table.to_string(index=False))` — Inspect all assumed profile values and calculated watts.
5. `def estimate_energy(profile, count, window_s):` — Define a reusable serial-workload energy calculator.
6. `    if count<0 or window_s<=0:` — Validate the basic workload and observation-window settings.
7. `        raise ValueError('Non-negative workload and positive window required')` — Reject invalid modeled values.
8. `    active_s=count*profile.inference_s` — Derive total active time from per-request latency and number of inferences.
9. `    feasible=active_s<=window_s` — Check that serial execution fits within the assumed observation period.
10. `    idle_s=max(0,window_s-active_s) if feasible else np.nan` — Compute remaining idle time only for feasible workloads.
11. `    active_j=profile.active_W*active_s if feasible else np.nan` — Calculate active energy in joules.
12. `    idle_j=profile.idle_W*idle_s if feasible else np.nan` — Calculate idle energy using its own power.
13. `    total_j=active_j+idle_j` — Sum active and idle energy components.
14. `    per_sample_j=total_j/count if feasible and count>0 else np.nan` — Amortize window energy over inferences only when a feasible positive workload exists.
15. `    return {'profile':profile.profile,'inferences':count,'window_s':window_s,'feasible':feasible,'active_s':active_s,'idle_s':idle_s,'active_J':active_j,'idle_J':idle_j,'total_J':total_j,'J_per_inference':per_sample_j}` — Return full model inputs and calculated quantities for audit.
16. `baseline_rows=[estimate_energy(row,100,10) for row in profile_table.itertuples(index=False)]` — Estimate one identical baseline workload for both virtual profiles.
17. `baseline=pd.DataFrame(baseline_rows)` — Create a profile comparison using the complete energy breakdown.
18. `print(baseline.round(4).to_string(index=False))` — Inspect active/idle energy and amortized joules per inference.
19. `assert baseline.feasible.all()` — Verify that the stated baseline fits the serial window for both profiles.

**What to observe:** The active and idle fractions explain why higher active power can still produce lower total energy. No physical Raspberry Pi or Jetson measurement occurs.

## Code cell 6 — Perform a workload sweep and visualize energy components

Use several workload sizes with a fixed virtual window. Flag infeasible configurations rather than extrapolating impossible energy estimates.


```python
observations=[]
for pinfo in profile_table.itertuples(index=False):
    for count in [20,60,100,180,260]:
        observations.append(estimate_energy(pinfo,count,10.0))
results=pd.DataFrame(observations)
print(results.round(4).to_string(index=False))
feasible=results[results.feasible].copy()
fig,axes=plt.subplots(1,3,figsize=(14,4))
axes[0].bar(baseline.profile,baseline.active_J,label='Active estimate')
axes[0].bar(baseline.profile,baseline.idle_J,bottom=baseline.active_J,label='Idle estimate')
axes[0].set_ylabel('Estimated window energy (J)'); axes[0].legend()
axes[0].tick_params(axis='x',rotation=15)
for name,group in feasible.groupby('profile'):
    axes[1].plot(group.inferences,group.total_J,'o-',label=name)
    axes[2].plot(group.inferences,group.J_per_inference,'o-',label=name)
axes[1].set(xlabel='Inferences',ylabel='Estimated total energy (J)')
axes[2].set(xlabel='Inferences',ylabel='Estimated J / inference')
axes[1].legend(); axes[2].legend(); plt.tight_layout(); plt.show()
print('Infeasible cases:',int((~results.feasible).sum()))
summary=baseline.copy()
profile_table.to_csv(output_dir/'assumed_profiles.csv',index=False)
```


### Line-by-line explanation

1. `observations=[]` — Prepare all profile/workload combinations.
2. `for pinfo in profile_table.itertuples(index=False):` — Evaluate each hypothetical device profile.
3. `    for count in [20,60,100,180,260]:` — Sweep different workload levels including a possibly infeasible workload.
4. `        observations.append(estimate_energy(pinfo,count,10.0))` — Add a complete estimated energy record for every scenario.
5. `results=pd.DataFrame(observations)` — Convert the list to a workload comparison table.
6. `print(results.round(4).to_string(index=False))` — Inspect feasibility flags and estimated energy values.
7. `feasible=results[results.feasible].copy()` — Keep physically consistent serial-workload cases for plots.
8. `fig,axes=plt.subplots(1,3,figsize=(14,4))` — Allocate a baseline stacked chart and two sensitivity charts.
9. `axes[0].bar(baseline.profile,baseline.active_J,label='Active estimate')` — Plot the modeled active energy component.
10. `axes[0].bar(baseline.profile,baseline.idle_J,bottom=baseline.active_J,label='Idle estimate')` — Stack modeled idle energy above active.
11. `axes[0].set_ylabel('Estimated window energy (J)'); axes[0].legend()` — Label estimated joules, not power or battery capacity.
12. `axes[0].tick_params(axis='x',rotation=15)` — Improve readability of profile names.
13. `for name,group in feasible.groupby('profile'):` — Plot valid workload cases individually for each virtual profile.
14. `    axes[1].plot(group.inferences,group.total_J,'o-',label=name)` — Compare total modeled energy versus workload.
15. `    axes[2].plot(group.inferences,group.J_per_inference,'o-',label=name)` — Compare window energy amortized per inference.
16. `axes[1].set(xlabel='Inferences',ylabel='Estimated total energy (J)')` — Label total window energy.
17. `axes[2].set(xlabel='Inferences',ylabel='Estimated J / inference')` — Label the amortized metric.
18. `axes[1].legend(); axes[2].legend(); plt.tight_layout(); plt.show()` — Show all three modeled energy comparisons.
19. `print('Infeasible cases:',int((~results.feasible).sum()))` — Explicitly report rejected workload/profile combinations.
20. `summary=baseline.copy()` — Keep baseline metrics separate from the workload sweep for CSV export.
21. `profile_table.to_csv(output_dir/'assumed_profiles.csv',index=False)` — Preserve modeling assumptions alongside results.

**What to observe:** Every energy result comes from assumed profiles. Do not quote them as measured or vendor-rated power use.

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

The complete program executed sequentially in the local host Python environment and produced 10 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| profile | inferences | window_s | feasible | active_s | idle_s | active_J | idle_J |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pi scenario | 20 | 10 | True | 0.8 | 9.2 | 2.4 | 9.2 |
| Pi scenario | 60 | 10 | True | 2.4 | 7.6 | 7.2 | 7.6 |
| Pi scenario | 100 | 10 | True | 4 | 6 | 12 | 6 |
| Pi scenario | 180 | 10 | True | 7.2 | 2.8 | 21.6 | 2.8 |
| Pi scenario | 260 | 10 | False | 10.4 | missing | missing | missing |

**Preview of summary.csv**

| profile | inferences | window_s | feasible | active_s | idle_s | active_J | idle_J | total_J |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pi scenario | 100 | 10 | True | 4 | 6 | 12 | 6 | 18 |
| Jetson scenario | 100 | 10 | True | 1.5 | 8.5 | 9 | 17 | 26 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Scenario | Active W | Idle W | Active time (s) | Total J | J/inference |
| --- | --- | --- | --- | --- | --- |
| Pi scenario |  |  |  |  |  |
| Jetson scenario |  |  |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Calculate both energy estimates by hand from the assumed profile values.
2. Explain why a higher-power device may or may not use less total energy for an equal workload.
3. State exactly what instruments and measurement procedure would be needed for a real hardware evaluation.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Evaluate both hypothetical profiles for workloads of 25, 50, 100, 150 and 200 inferences and windows of 5 and 10 s. Reject infeasible workloads; plot total energy and energy per inference. Determine whether the preferred profile changes with workload.
2. Perform a sensitivity analysis by varying active current and latency independently by ±20% while holding the window and idle assumptions fixed. Quantify the energy changes and explain which assumption most affects model selection; label every value as estimated.

## Advanced viva voce
1. Why does energy per inference change with workload even at fixed active power and latency?
2. What happens when active duration exceeds the observation window?
3. Why can comparing active watts alone reverse the device ranking?
4. How does a faster inference reduce active energy but increase modeled idle time?
5. What measurement protocol would distinguish model inference energy from board baseline consumption?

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
