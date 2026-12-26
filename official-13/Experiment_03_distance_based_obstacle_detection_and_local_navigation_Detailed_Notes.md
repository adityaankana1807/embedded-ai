# Experiment 03 — Distance-based obstacle detection and local navigation

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Detect obstacles using distance sensor readings and make navigation decisions locally on an embedded device.

## 2. What students will learn
Test boundaries, missing measurements and command oscillation. Distinguish policy agreement from real collision avoidance.

## 3. Background theory: Local obstacle policy and validation
A simulated forward distance sensor reports centimeters. Local navigation uses three bands: below 20 cm STOP; from 20 to below 50 cm SLOW; at least 50 cm FORWARD. Invalid distances cause STOP with a warning. Processing is virtual; no robot moves. The thresholds are classroom assumptions, not calibrated stopping distances.

A policy maps each valid distance to STOP, SLOW or FORWARD using exact inequalities. Invalid values need a separate code path. A noisy measured distance can fall across a boundary while its ideal value stays on the other side. The teacher rule is an oracle for this exercise only, not a collision safety specification.

**Mathematical interpretation and worked example:** At 19.9 cm the rule is STOP; at 20 it is SLOW; at 50 it is FORWARD. At speed v and control delay Δt, a virtual vehicle moves vΔt before reacting; actual stopping distance also depends on braking and surface, which are not modeled.

**Operational flow:**  
```text
Ideal trajectory → virtual sensor noise → validate → threshold policy → compare to ideal decisions → visualization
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
1. Derive the exact decision for distances 19.9, 20, 49.9 and 50 cm. Why should boundary conditions be tested explicitly?
2. Assume a virtual robot travels at 0.4 m/s and response delay is 0.15 s. Compute distance traveled before a stop command can take effect; explain why thresholds alone do not guarantee safety.
3. Specify a truth table for valid, zero, negative, NaN and infinite readings. Why must fault checking take priority over navigation rules?
4. Compare a local controller and a cloud controller with 20 ms and 200 ms response times. Calculate the extra distance traveled at 0.4 m/s under the given assumptions.
5. Design an obstacle policy with front, left and right distances. Explain how to handle ties, missing values and insufficient clearance.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_03_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_03_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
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
d = np.array([80,55,49,30,20,19,8,60,np.nan,-5,100])
def decide(x):
    if not np.isfinite(x) or x <= 0:
        return 'FAULT-STOP'
    if x < 20:
        return 'STOP'
    if x < 50:
        return 'SLOW'
    return 'FORWARD'
```


### Line-by-line explanation

1. `import numpy as np` — Import numeric helpers for validation and data arrays.
2. `import matplotlib.pyplot as plt` — Import plotting functions.
3. `d = np.array([80,55,49,30,20,19,8,60,np.nan,-5,100])` — Generate near, far, boundary and invalid virtual readings.
4. `def decide(x):` — Define a function that receives a single distance.
5. `    if not np.isfinite(x) or x <= 0:` — Detect missing, non-finite and non-positive inputs.
6. `        return 'FAULT-STOP'` — Return a virtual fault stop command.
7. `    if x < 20:` — Test the critical near-obstacle range.
8. `        return 'STOP'` — Return the stop decision without sending motor signals.
9. `    if x < 50:` — Test the caution range after excluding critical obstacles.
10. `        return 'SLOW'` — Return a low-speed virtual command.
11. `    return 'FORWARD'` — The remaining valid distances are classified as clear.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `commands = [decide(x) for x in d]` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
commands = [decide(x) for x in d]
for i,(x,cmd) in enumerate(zip(d,commands)):
    print(i,x,cmd)
plt.plot(d,'o-',label='virtual distance')
plt.axhline(20,ls='--',color='red',label='stop threshold')
plt.axhline(50,ls=':',label='slow threshold')
plt.xlabel('sample'); plt.ylabel('distance (cm)')
plt.legend(); plt.show()
```


### Line-by-line explanation

1. `commands = [decide(x) for x in d]` — Apply the local policy to all sensor samples.
2. `for i,(x,cmd) in enumerate(zip(d,commands)):` — Pair each input with its output and sample index.
3. `    print(i,x,cmd)` — Print the simulated navigation log.
4. `plt.plot(d,'o-',label='virtual distance')` — Plot distance vs sample index.
5. `plt.axhline(20,ls='--',color='red',label='stop threshold')` — Draw the critical distance boundary.
6. `plt.axhline(50,ls=':',label='slow threshold')` — Draw the clear-path threshold.
7. `plt.xlabel('sample'); plt.ylabel('distance (cm)')` — Label axes with their physical units.
8. `plt.legend(); plt.show()` — Show the input trace and thresholds.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Construct a test oracle and verify edge cases

Before examining noisy trajectories, verify that the policy returns the expected command at exact boundaries, malformed values and valid values.


```python
boundary_cases = [(19.9,'STOP'),(20.0,'SLOW'),(49.9,'SLOW'),(50.0,'FORWARD'),(np.nan,'FAULT-STOP'),(0.0,'FAULT-STOP'),(-1.0,'FAULT-STOP'),(np.inf,'FAULT-STOP')]
test_rows = []
for value, expected in boundary_cases:
    actual = decide(value)
    test_rows.append([value, expected, actual, expected==actual])
boundary_report = pd.DataFrame(test_rows, columns=['distance_cm','expected','actual','pass'])
print(boundary_report.to_string(index=False))
assert boundary_report['pass'].all()
n = 100
dt = 0.2
virtual_t = np.arange(n)*dt
distance_rng = np.random.default_rng(19)
ground_distance = np.interp(np.arange(n),[0,25,55,75,99],[90,25,8,45,85])
measured_distance = ground_distance + distance_rng.normal(0,2.5,n)
measured_distance[[15,64]] = np.nan
expected_commands = [decide(x) for x in ground_distance]
command_log = [decide(x) for x in measured_distance]
results = pd.DataFrame({'time_s':virtual_t,'ideal_cm':ground_distance,'observed_cm':measured_distance,'oracle':expected_commands,'command':command_log})
results['agreement'] = results.oracle==results.command
results['transition'] = results.command.ne(results.command.shift())
results.loc[0,'transition'] = False
print(results.iloc[10:20].round(2).to_string(index=False))
```


### Line-by-line explanation

1. `boundary_cases = [(19.9,'STOP'),(20.0,'SLOW'),(49.9,'SLOW'),(50.0,'FORWARD'),(np.nan,'FAULT-STOP'),(0.0,'FAULT-STOP'),(-1.0,'FAULT-STOP'),(np.inf,'FAULT-STOP')]` — Define test pairs independently from the student controller.
2. `test_rows = []` — Prepare a boundary-check record.
3. `for value, expected in boundary_cases:` — Evaluate all stated test cases systematically.
4. `    actual = decide(value)` — Apply the original edge decision function to one observation.
5. `    test_rows.append([value, expected, actual, expected==actual])` — Store expected, actual and test pass flag.
6. `boundary_report = pd.DataFrame(test_rows, columns=['distance_cm','expected','actual','pass'])` — Build a readable unit-test table.
7. `print(boundary_report.to_string(index=False))` — Inspect failures rather than assuming the rule works.
8. `assert boundary_report['pass'].all()` — Enforce the explicitly defined classroom policy.
9. `n = 100` — Define a simulated mission length.
10. `dt = 0.2` — Assume a virtual 200 ms sample interval.
11. `virtual_t = np.arange(n)*dt` — Create a virtual clock for the mission.
12. `distance_rng = np.random.default_rng(19)` — Use a dedicated repeatable sensor-noise generator.
13. `ground_distance = np.interp(np.arange(n),[0,25,55,75,99],[90,25,8,45,85])` — Interpolate a virtual approach, obstacle and retreat trajectory.
14. `measured_distance = ground_distance + distance_rng.normal(0,2.5,n)` — Add synthetic range measurement noise in centimeters.
15. `measured_distance[[15,64]] = np.nan` — Inject two missing readings to demonstrate the fault path.
16. `expected_commands = [decide(x) for x in ground_distance]` — Apply the stated threshold policy to the ideal virtual distance.
17. `command_log = [decide(x) for x in measured_distance]` — Apply the policy to noisy virtual sensor readings.
18. `results = pd.DataFrame({'time_s':virtual_t,'ideal_cm':ground_distance,'observed_cm':measured_distance,'oracle':expected_commands,'command':command_log})` — Align ideal and observed policy outputs for evaluation.
19. `results['agreement'] = results.oracle==results.command` — Compare each observed action with the ideal policy.
20. `results['transition'] = results.command.ne(results.command.shift())` — Identify changes in the commanded state, including the first record.
21. `results.loc[0,'transition'] = False` — Exclude initial state assignment from transition counts.
22. `print(results.iloc[10:20].round(2).to_string(index=False))` — Inspect records around an injected missing reading.

**What to observe:** A rule test can pass every boundary case yet still disagree with ground-truth decisions when noisy observations cross a threshold.

## Code cell 5 — Audit navigation commands and plot the virtual trajectory

Quantify noisy-input disagreement and separately count potentially problematic CLEAR/FORWARD decisions under an instructor-defined threshold. This is a simulated policy audit, not a robotics safety certification.


```python
command_order = ['STOP','SLOW','FORWARD','FAULT-STOP']
agreement = pd.crosstab(results.oracle,results.command).reindex(index=command_order,columns=command_order,fill_value=0)
print(agreement)
false_forward = ((results.oracle=='STOP') & (results.command=='FORWARD')).sum()
print('Agreement:',results.agreement.mean(),'Transitions:',results.transition.sum(),'False-forward:',false_forward)
fig, axes = plt.subplots(2,1,figsize=(11,6),sharex=True)
axes[0].plot(virtual_t,ground_distance,'--',label='Ideal distance')
axes[0].plot(virtual_t,measured_distance,'.-',label='Observed distance')
axes[0].axhline(20,color='red',ls=':')
axes[0].axhline(50,color='orange',ls=':')
axes[0].set_ylabel('Distance (cm)'); axes[0].legend()
code_map = {name:i for i,name in enumerate(command_order)}
axes[1].step(virtual_t,results.oracle.map(code_map),where='post',label='Ideal rule')
axes[1].step(virtual_t,results.command.map(code_map),where='post',label='Noisy sensor',alpha=.75)
axes[1].set(yticks=list(code_map.values()),yticklabels=command_order,xlabel='Virtual time (s)')
axes[1].legend(); plt.tight_layout(); plt.show()
```


### Line-by-line explanation

1. `command_order = ['STOP','SLOW','FORWARD','FAULT-STOP']` — Set a stable order for categorical reporting and visualization.
2. `agreement = pd.crosstab(results.oracle,results.command).reindex(index=command_order,columns=command_order,fill_value=0)` — Construct an expected-versus-observed command table.
3. `print(agreement)` — Inspect the command pairs causing disagreement.
4. `false_forward = ((results.oracle=='STOP') & (results.command=='FORWARD')).sum()` — Count a critical policy discrepancy using ideal STOP as the reference.
5. `print('Agreement:',results.agreement.mean(),'Transitions:',results.transition.sum(),'False-forward:',false_forward)` — Summarize the virtual controller's decisions.
6. `fig, axes = plt.subplots(2,1,figsize=(11,6),sharex=True)` — Allocate shared-time plots for sensing and action.
7. `axes[0].plot(virtual_t,ground_distance,'--',label='Ideal distance')` — Plot distance without sensor noise.
8. `axes[0].plot(virtual_t,measured_distance,'.-',label='Observed distance')` — Plot the simulated measurement with fault gaps.
9. `axes[0].axhline(20,color='red',ls=':')` — Mark the critical obstacle boundary.
10. `axes[0].axhline(50,color='orange',ls=':')` — Mark the caution/clear boundary.
11. `axes[0].set_ylabel('Distance (cm)'); axes[0].legend()` — Label the range trace.
12. `code_map = {name:i for i,name in enumerate(command_order)}` — Encode named decisions as plot positions.
13. `axes[1].step(virtual_t,results.oracle.map(code_map),where='post',label='Ideal rule')` — Plot the reference decision sequence.
14. `axes[1].step(virtual_t,results.command.map(code_map),where='post',label='Noisy sensor',alpha=.75)` — Plot actual virtual decisions alongside the reference.
15. `axes[1].set(yticks=list(code_map.values()),yticklabels=command_order,xlabel='Virtual time (s)')` — Label commands without treating their numeric positions as physical magnitudes.
16. `axes[1].legend(); plt.tight_layout(); plt.show()` — Display the comparative trajectory.

**What to observe:** Interpret disagreement around thresholds. Even zero false-forward events in this synthetic sample cannot prove collision-free physical operation.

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

The complete program executed sequentially in the local host Python environment and produced 100 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| time_s | ideal_cm | observed_cm | oracle | command | agreement | transition |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 90 | 89.07 | FORWARD | FORWARD | True | False |
| 0.2 | 87.4 | 89.89 | FORWARD | FORWARD | True | False |
| 0.4 | 84.8 | 85.84 | FORWARD | FORWARD | True | False |
| 0.6 | 82.2 | 80.65 | FORWARD | FORWARD | True | False |
| 0.8 | 79.6 | 81.28 | FORWARD | FORWARD | True | False |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Sample | Distance (cm) | Valid? | Command | Reason |
| --- | --- | --- | --- | --- |
| 2 | 49 |  |  |  |
| 4 | 20 |  |  |  |
| 5 | 19 |  |  |  |
| 8 | missing |  |  |  |
| 9 | -5 |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Verify the decisions at exactly 20 cm and exactly 50 cm.
2. Explain how a timeout differs from a valid long distance.
3. State why the policy is not evidence of collision avoidance in a real robot.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Extend the rule engine to three virtual sensors. Implement STOP, SLOW, FORWARD, TURN LEFT/RIGHT and FAULT-STOP with deterministic tie-breaking. Test at least 12 cases including boundaries and missing values; provide a confusion or decision-agreement table against your stated oracle.
2. Simulate a noisy distance oscillating around 20 cm. Compare instantaneous thresholds, hysteresis and a three-sample rule using command changes, stop delay and false-forward count. Explain the safety trade-offs of delaying STOP.

## Advanced viva voce
1. Why is an unchecked NaN particularly dangerous in threshold comparisons?
2. How would you define and test a tie when both side clearances are equal?
3. Why can a STOP decision still fail to prevent a collision on real hardware?
4. Which metric reveals oscillatory behavior better than command accuracy?
5. What data would you need to calibrate a physical stopping-distance threshold?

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
