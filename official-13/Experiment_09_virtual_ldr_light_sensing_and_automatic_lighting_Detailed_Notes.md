# Experiment 09 — Virtual LDR light sensing and automatic lighting

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Incorporate a Light Dependent Resistor (LDR) with Arduino and acquire light intensity data to automatically control lighting conditions.

## 2. What students will learn
Compare raw voltage, reconstructed voltage, quantization error, activation thresholds and policy switching. No physical Arduino pin is configured.

## 3. Background theory: Voltage-divider and ADC modeling
An LDR becomes less resistive when illumination increases. Assume a voltage divider with LDR connected to 5 V and a 10 kΩ fixed resistor to ground: Vout=5×Rfixed/(RLDR+Rfixed). Simulate an ideal 10-bit ADC: count = round(1023×Vout/5). In this orientation a brighter environment produces more counts. Turn the virtual lamp ON for counts below 300, OFF above 500, otherwise hold state. Resistances are synthetic rather than calibrated lux.

An LDR is a variable resistor, not itself a voltage source. In the assumed orientation the LDR connects to the supply and a fixed resistor to ground; the output rises when LDR resistance falls. An ideal ADC represents a continuous voltage using rounded integer codes. Real boards require calibrated references, actual component characterization and safe wiring.

**Mathematical interpretation and worked example:** Vout=Vcc×Rfixed/(Rldr+Rfixed). With 5 V and both resistors 10 kΩ, Vout=2.5 V. ADC=round(1023×Vout/5) gives approximately 512 for a 10-bit range; the nominal ideal code step is 5/1023 V. Resistance is not calibrated lux.

**Operational flow:**  
```text
Synthetic resistance → divider equation → ADC quantization → hysteresis → virtual lamp state → sensitivity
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
1. Derive the voltage-divider formula and compute output voltage and rounded 10-bit ADC count for LDR resistances 2 kΩ, 10 kΩ and 90 kΩ with a 10 kΩ fixed resistor.
2. Using the given divider orientation, calculate the LDR resistance corresponding approximately to ADC counts 300 and 500. Discuss the direction of switching.
3. Reverse the positions of the LDR and fixed resistor. Derive the new voltage equation and explain how the lamp decision conditions must change.
4. Calculate the nominal voltage increment between adjacent codes for the ideal 5 V, 10-bit model. Explain quantization error and why ADC count is not calibrated lux.
5. For initially OFF lamp states and ADC sequence 280, 310, 480, 510, 450, 290, trace the output and explain the role of hysteresis.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_09_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_09_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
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
ldr = np.array([90000,40000,25000,15000,9000,4000,2000,12000,35000])
fixed, vcc = 10000, 5.0
vout = vcc*fixed/(ldr+fixed)
adc = np.rint(vout/vcc*1023).astype(int)
lamp = False
states = []
```


### Line-by-line explanation

1. `import numpy as np` — Import arrays and mathematical operations.
2. `import matplotlib.pyplot as plt` — Import plotting utilities.
3. `ldr = np.array([90000,40000,25000,15000,9000,4000,2000,12000,35000])` — Define simulated LDR resistance values in ohms.
4. `fixed, vcc = 10000, 5.0` — Set the fixed resistor and supply voltage assumptions.
5. `vout = vcc*fixed/(ldr+fixed)` — Calculate ideal divider output; LDR is on the supply side.
6. `adc = np.rint(vout/vcc*1023).astype(int)` — Quantize the voltage to an ideal ten-bit ADC count.
7. `lamp = False` — Start with the virtual lamp OFF.
8. `states = []` — Store the output state for every light sample.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `for i,n in enumerate(adc):` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
for i,n in enumerate(adc):
    if n<300: lamp=True
    elif n>500: lamp=False
    states.append(int(lamp))
    print(i,ldr[i],round(vout[i],3),n,'ON' if lamp else 'OFF')
plt.plot(adc,'o-',label='ADC count')
plt.axhline(300,ls='--'); plt.axhline(500,ls=':')
plt.ylabel('ADC count'); plt.legend(); plt.show()
plt.step(range(len(states)),states,where='post')
plt.yticks([0,1],['OFF','ON']); plt.show()
```


### Line-by-line explanation

1. `for i,n in enumerate(adc):` — Evaluate each simulated ADC result.
2. `    if n<300: lamp=True` — Switch the lamp on when the reading indicates darkness.
3. `    elif n>500: lamp=False` — Switch the lamp off in brighter conditions.
4. `    states.append(int(lamp))` — Retain the current binary state for the plot.
5. `    print(i,ldr[i],round(vout[i],3),n,'ON' if lamp else 'OFF')` — Print resistance, voltage, ADC count and output.
6. `plt.plot(adc,'o-',label='ADC count')` — Plot the simulated analog-to-digital output.
7. `plt.axhline(300,ls='--'); plt.axhline(500,ls=':')` — Display the two switching thresholds.
8. `plt.ylabel('ADC count'); plt.legend(); plt.show()` — Label and display the ADC trace.
9. `plt.step(range(len(states)),states,where='post')` — Visualize lamp switching over samples.
10. `plt.yticks([0,1],['OFF','ON']); plt.show()` — Display the binary virtual actuator state.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Analyze the resistance-to-voltage-to-code conversion

Sweep resistance values over an assumed light range, inspect ideal voltage and ADC quantization error, and validate the circuit orientation. Resistance is a synthetic proxy, not a lux measurement.


```python
def divider_voltage(resistance_ohm,fixed_ohm=10000,supply_v=5.0):
    resistance=np.asarray(resistance_ohm,dtype=float)
    if np.any(~np.isfinite(resistance)) or np.any(resistance<=0) or fixed_ohm<=0 or supply_v<=0:
        raise ValueError('Positive finite resistances and supply required')
    return supply_v*fixed_ohm/(resistance+fixed_ohm)
def adc_code(voltage,bits=10,reference=5.0):
    max_code=2**bits-1
    clipped=np.clip(np.asarray(voltage),0,reference)
    return np.rint(clipped/reference*max_code).astype(int)
resistance_sweep=np.geomspace(1000,100000,28)
voltage_sweep=divider_voltage(resistance_sweep)
counts10=adc_code(voltage_sweep,10)
counts8=adc_code(voltage_sweep,8)
reconstructed10=counts10*5/1023
reconstructed8=counts8*5/255
conversion_table=pd.DataFrame({'LDR_ohm':resistance_sweep,'voltage_V':voltage_sweep,'adc10':counts10,'adc8':counts8,'error10_mV':1000*(reconstructed10-voltage_sweep),'error8_mV':1000*(reconstructed8-voltage_sweep)})
print(conversion_table.iloc[[0,5,10,15,20,27]].round(3).to_string(index=False))
assert np.all(np.diff(voltage_sweep)<0)
fig,axes=plt.subplots(1,2,figsize=(10,4))
axes[0].semilogx(resistance_sweep,voltage_sweep,'o-'); axes[0].set(xlabel='LDR resistance (ohm)',ylabel='Divider output (V)')
axes[1].semilogx(resistance_sweep,conversion_table.error10_mV,label='10-bit')
axes[1].semilogx(resistance_sweep,conversion_table.error8_mV,label='8-bit')
axes[1].set(xlabel='LDR resistance (ohm)',ylabel='Reconstruction error (mV)'); axes[1].legend()
plt.tight_layout(); plt.show()
```


### Line-by-line explanation

1. `def divider_voltage(resistance_ohm,fixed_ohm=10000,supply_v=5.0):` — Create a voltage-divider calculator with explicitly stated component values.
2. `    resistance=np.asarray(resistance_ohm,dtype=float)` — Normalize scalar or vector resistance inputs into a numeric array.
3. `    if np.any(~np.isfinite(resistance)) or np.any(resistance<=0) or fixed_ohm<=0 or supply_v<=0:` — Check the simplified model's valid range.
4. `        raise ValueError('Positive finite resistances and supply required')` — Reject invalid physical inputs rather than silently divide.
5. `    return supply_v*fixed_ohm/(resistance+fixed_ohm)` — Calculate voltage for the LDR on top and fixed resistor to ground.
6. `def adc_code(voltage,bits=10,reference=5.0):` — Define an ideal ADC with adjustable bit resolution and reference voltage.
7. `    max_code=2**bits-1` — Compute the largest unsigned code for this resolution.
8. `    clipped=np.clip(np.asarray(voltage),0,reference)` — Constrain input voltage to the ideal ADC input interval.
9. `    return np.rint(clipped/reference*max_code).astype(int)` — Map voltage to rounded discrete code.
10. `resistance_sweep=np.geomspace(1000,100000,28)` — Generate logarithmically spaced resistance values covering bright and dark assumptions.
11. `voltage_sweep=divider_voltage(resistance_sweep)` — Calculate ideal voltage for each resistance.
12. `counts10=adc_code(voltage_sweep,10)` — Convert to 10-bit digital codes.
13. `counts8=adc_code(voltage_sweep,8)` — Convert the same signal to lower-resolution 8-bit codes.
14. `reconstructed10=counts10*5/1023` — Convert 10-bit codes back to approximate voltage.
15. `reconstructed8=counts8*5/255` — Convert 8-bit codes back to approximate voltage.
16. `conversion_table=pd.DataFrame({'LDR_ohm':resistance_sweep,'voltage_V':voltage_sweep,'adc10':counts10,'adc8':counts8,'error10_mV':1000*(reconstructed10-voltage_sweep),'error8_mV':1000*(reconstructed8-voltage_sweep)})` — Present conversion stages and signed reconstruction errors.
17. `print(conversion_table.iloc[[0,5,10,15,20,27]].round(3).to_string(index=False))` — Inspect representative points over the synthetic light range.
18. `assert np.all(np.diff(voltage_sweep)<0)` — Verify that voltage decreases when the assumed LDR resistance increases.
19. `fig,axes=plt.subplots(1,2,figsize=(10,4))` — Allocate transfer-curve and error plots.
20. `axes[0].semilogx(resistance_sweep,voltage_sweep,'o-'); axes[0].set(xlabel='LDR resistance (ohm)',ylabel='Divider output (V)')` — Show the nonlinear voltage-divider relationship.
21. `axes[1].semilogx(resistance_sweep,conversion_table.error10_mV,label='10-bit')` — Show 10-bit quantization reconstruction error.
22. `axes[1].semilogx(resistance_sweep,conversion_table.error8_mV,label='8-bit')` — Compare the coarser 8-bit reconstruction error.
23. `axes[1].set(xlabel='LDR resistance (ohm)',ylabel='Reconstruction error (mV)'); axes[1].legend()` — Add units and resolution legend.
24. `plt.tight_layout(); plt.show()` — Display the ideal circuit model and ADC quantization analysis.

**What to observe:** Higher resolution provides finer nominal steps, but it does not eliminate sensor noise, component tolerances or calibration requirements.

## Code cell 5 — Simulate changing illumination and analyze switching

Use a synthetic daily light cycle with resistance fluctuations and compare two hysteresis bands while holding the signal constant.


```python
n=96
minute=np.arange(n)*15
light_rng=np.random.default_rng(44)
ideal_resistance=3000+68000*(.5+.5*np.cos(2*np.pi*np.arange(n)/n))**2
noisy_resistance=np.maximum(100,ideal_resistance+light_rng.normal(0,1800,n))
adc_trace=adc_code(divider_voltage(noisy_resistance),10)
def lamp_controller(counts, on_boundary, off_boundary):
    if on_boundary>=off_boundary:
        raise ValueError('Expected ON boundary below OFF boundary')
    state=False
    output=[]
    for count in counts:
        if count<on_boundary: state=True
        elif count>off_boundary: state=False
        output.append(int(state))
    return np.array(output)
wide=lamp_controller(adc_trace,300,500)
narrow=lamp_controller(adc_trace,380,420)
results=pd.DataFrame({'minute':minute,'ldr_ohm':noisy_resistance,'voltage_V':divider_voltage(noisy_resistance),'adc_count':adc_trace,'wide_lamp':wide,'narrow_lamp':narrow})
summary=pd.DataFrame({'policy':['wide','narrow'],'switches':[np.count_nonzero(np.diff(wide)),np.count_nonzero(np.diff(narrow))],'on_minutes':[15*wide.sum(),15*narrow.sum()]})
print(summary.to_string(index=False))
fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)
axes[0].plot(minute/60,adc_trace,'.-',label='Virtual ADC')
axes[0].axhline(300,ls=':',color='red'); axes[0].axhline(500,ls=':',color='green')
axes[0].set_ylabel('ADC count'); axes[0].legend()
axes[1].step(minute/60,wide,where='post',label='Wide band')
axes[1].step(minute/60,narrow,where='post',label='Narrow band',alpha=.75)
axes[1].set(xlabel='Virtual hour',yticks=[0,1],yticklabels=['OFF','ON']); axes[1].legend()
plt.tight_layout(); plt.show()
conversion_table.to_csv(output_dir/'adc_conversion_sweep.csv',index=False)
```


### Line-by-line explanation

1. `n=96` — Choose 96 virtual time samples covering one classroom cycle.
2. `minute=np.arange(n)*15` — Use an assumed 15-minute interval for virtual illumination changes.
3. `light_rng=np.random.default_rng(44)` — Make the noise repeatable.
4. `ideal_resistance=3000+68000*(.5+.5*np.cos(2*np.pi*np.arange(n)/n))**2` — Model high resistance in darkness and low resistance during bright conditions.
5. `noisy_resistance=np.maximum(100,ideal_resistance+light_rng.normal(0,1800,n))` — Add sensor-like jitter while keeping resistance positive.
6. `adc_trace=adc_code(divider_voltage(noisy_resistance),10)` — Convert the entire virtual resistance sequence to 10-bit observations.
7. `def lamp_controller(counts, on_boundary, off_boundary):` — Implement a reusable hysteresis controller.
8. `    if on_boundary>=off_boundary:` — Verify that the dark-side threshold is lower than the bright-side threshold.
9. `        raise ValueError('Expected ON boundary below OFF boundary')` — Prevent ambiguous control settings.
10. `    state=False` — Define the initial virtual lamp state.
11. `    output=[]` — Store output for each sample.
12. `    for count in counts:` — Traverse light measurements in chronological order.
13. `        if count<on_boundary: state=True` — Turn ON at low voltage/low illumination for this circuit orientation.
14. `        elif count>off_boundary: state=False` — Turn OFF at sufficiently high ADC counts.
15. `        output.append(int(state))` — Preserve the prior state when the observation lies in the band.
16. `    return np.array(output)` — Return a discrete virtual actuator vector.
17. `wide=lamp_controller(adc_trace,300,500)` — Evaluate the original hysteresis band.
18. `narrow=lamp_controller(adc_trace,380,420)` — Evaluate a narrower comparison band.
19. `results=pd.DataFrame({'minute':minute,'ldr_ohm':noisy_resistance,'voltage_V':divider_voltage(noisy_resistance),'adc_count':adc_trace,'wide_lamp':wide,'narrow_lamp':narrow})` — Align the sensor, converted values and both controller actions.
20. `summary=pd.DataFrame({'policy':['wide','narrow'],'switches':[np.count_nonzero(np.diff(wide)),np.count_nonzero(np.diff(narrow))],'on_minutes':[15*wide.sum(),15*narrow.sum()]})` — Calculate switch counts and discrete simulated ON durations.
21. `print(summary.to_string(index=False))` — Compare switching behaviour using numeric metrics.
22. `fig,axes=plt.subplots(2,1,figsize=(10,6),sharex=True)` — Share the virtual time axis between measurements and control.
23. `axes[0].plot(minute/60,adc_trace,'.-',label='Virtual ADC')` — Display the actual input to the controller.
24. `axes[0].axhline(300,ls=':',color='red'); axes[0].axhline(500,ls=':',color='green')` — Plot the original ON and OFF boundaries.
25. `axes[0].set_ylabel('ADC count'); axes[0].legend()` — Identify the dimensionless digital count.
26. `axes[1].step(minute/60,wide,where='post',label='Wide band')` — Plot the original lamp state as a step sequence.
27. `axes[1].step(minute/60,narrow,where='post',label='Narrow band',alpha=.75)` — Compare the alternate hysteresis band.
28. `axes[1].set(xlabel='Virtual hour',yticks=[0,1],yticklabels=['OFF','ON']); axes[1].legend()` — Use categorical virtual lamp states.
29. `plt.tight_layout(); plt.show()` — Display the two policy traces.
30. `conversion_table.to_csv(output_dir/'adc_conversion_sweep.csv',index=False)` — Export the transfer curve and quantization results.

**What to observe:** Compare switch counts and simulated ON duration rather than assuming a wider hysteresis band always saves energy.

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

The complete program executed sequentially in the local host Python environment and produced 96 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| minute | ldr_ohm | voltage_V | adc_count | wide_lamp | narrow_lamp |
| --- | --- | --- | --- | --- | --- |
| 0 | 7.36e+04 | 0.5981 | 122 | 1 | 1 |
| 15 | 7.104e+04 | 0.617 | 126 | 1 | 1 |
| 30 | 7.101e+04 | 0.6172 | 126 | 1 | 1 |
| 45 | 7.175e+04 | 0.6117 | 125 | 1 | 1 |
| 60 | 7.019e+04 | 0.6235 | 128 | 1 | 1 |

**Preview of summary.csv**

| policy | switches | on_minutes |
| --- | --- | --- |
| wide | 2 | 765 |
| narrow | 2 | 795 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Sample | LDR (Ω) | Vout (V) | ADC count | Lamp state |
| --- | --- | --- | --- | --- |
| 0 | 90000 |  |  |  |
| 2 | 25000 |  |  |  |
| 4 | 9000 |  |  |  |
| 6 | 2000 |  |  |  |
| 8 | 35000 |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Calculate Vout and expected ADC count for 10 kΩ LDR.
2. Explain why the lamp state may remain unchanged in the 300–500 count band.
3. Discuss why resistance values are not a lux calibration.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Implement both divider orientations and evaluate a logarithmic synthetic resistance sweep. Derive equivalent ADC thresholds, plot voltage/count/state for each orientation and verify identical lamp decisions after threshold transformation.
2. Add reproducible resistance noise near both thresholds. Compare single threshold, hysteresis and moving-median hysteresis using transitions, ON duration and response delay. Evaluate 8-bit versus 10-bit ADC quantization with thresholds converted consistently.

## Advanced viva voce
1. Why does the ADC response increase with brightness in the original orientation?
2. Why does swapping divider components reverse the desired comparison?
3. What is the effect of selecting a different fixed resistor on sensitivity around the threshold?
4. How does ADC clipping differ from ordinary quantization error?
5. What calibration and hardware measurements are required to map ADC counts to illuminance?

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
