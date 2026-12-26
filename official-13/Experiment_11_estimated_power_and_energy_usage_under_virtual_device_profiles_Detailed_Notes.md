# Experiment 11 — Estimated power and energy usage under virtual device profiles

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Examine the power consumption and energy usage of an embedded AI application during model execution using Raspberry Pi / NVIDIA Jetson Nano.

## Theory and simulation assumptions
Use hypothetical device profiles only, not measured or vendor-rated Raspberry Pi / Jetson power. Power P = V×I in watts, energy E = P×t in joules. For N inferences with assumed latency t per sample, total energy = N×P×t. Estimate energy under active and idle assumptions over a fixed observation window. A real study needs calibrated power instrumentation, device-specific workload and voltage/current traces.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. What is electrical power in watts?
2. What is energy in joules?
3. How do power and execution time affect energy per inference?
4. What is an active vs idle power model?
5. Why must estimated values not be described as measured device power?

## Algorithm / flow
1. Prepare synthetic input or built-in data and the fixed assumptions.
2. Instantiate the model / policy or virtual sensor formula.
3. Execute the program with its original parameters.
4. Observe the console/plots, record the supplied metrics and calculate the requested quantities.
5. Modify one controlled variable in the post-lab, rerun and compare. Retain the original run.

## Full runnable Python program
```python
import matplotlib.pyplot as plt
profiles = [('Pi scenario',5.0,.6,.2,.04),('Jetson scenario',5.0,1.2,.4,.015)]
n, window = 100, 10.0
names, energies = [],[]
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
plt.show()
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import matplotlib.pyplot as plt` | Import plotting tools to compare modeled energy. |
| 2 | `profiles = [('Pi scenario',5.0,.6,.2,.04),('Jetson scenario',5.0,1.2,.4,.015)]` | Define hypothetical names, volts, active amps, idle amps and seconds per inference. |
| 3 | `n, window = 100, 10.0` | Assume 100 serial inferences within a ten-second observation window. |
| 4 | `names, energies = [],[]` | Prepare data for the comparison chart. |
| 5 | `for name,v,ia,ii,lat in profiles:` | Read the assumptions for each virtual device scenario. |
| 6 | `    active = n*lat` | Calculate the total active time for all inferences. |
| 7 | `    if active>window: raise ValueError('Window too short')` | Reject an impossible serial workload scenario. |
| 8 | `    idle = window-active` | Calculate the remaining idle time. |
| 9 | `    pa,pi = v*ia,v*ii` | Convert assumed active and idle currents to power in watts. |
| 10 | `    ea,ei = pa*active,pi*idle` | Estimate active and idle energy in joules. |
| 11 | `    total = ea+ei` | Add energy across the complete window. |
| 12 | `    print(name,'active W',pa,'idle W',pi,'total J',total,'J/inference',total/n)` | Report assumed-model power, window energy and amortized energy per inference. |
| 13 | `    names.append(name); energies.append(total)` | Collect scenario names and total energy. |
| 14 | `plt.bar(names,energies)` | Plot modeled window energy for each scenario. |
| 15 | `plt.ylabel('estimated energy (J)'); plt.title('Hypothetical profiles only')` | Label the chart explicitly as an estimate. |
| 16 | `plt.show()` | Display the energy comparison. |

## Observation record

| Scenario | Active W | Idle W | Active time (s) | Total J | J/inference |
| --- | --- | --- | --- | --- | --- |
| Pi scenario |  |  |  |  |  |
| Jetson scenario |  |  |  |  |  |

## Interpretation and analysis
1. Calculate both energy estimates by hand from the assumed profile values.
2. Explain why a higher-power device may or may not use less total energy for an equal workload.
3. State exactly what instruments and measurement procedure would be needed for a real hardware evaluation.

## Post-lab activities
1. Keep the window fixed and vary workload size from 25 to 200; reject impossible profiles and plot estimated energy.
2. Vary latency and active current independently by ±20%; analyze sensitivity of estimated energy per inference.

## Viva practice
1. What is a joule?
2. What is the difference between power and energy?
3. What is the modeled idle time?
4. What are the assumed inputs in this experiment?
5. Can these results establish real device battery life?

## Troubleshooting
- **NameError:** restart the runtime and rerun the complete program cell; keep variable names and indentation intact.
- **ModuleNotFoundError:** install the missing library in a separate notebook cell and restart if asked.
- **SyntaxError/IndentationError:** copy from the original notebook, not a wrapped PDF line.
- **Unexpected results:** verify seeds, thresholds, input shapes, data units, library versions and whether a value is modeled or measured.
- Record actual outputs; do not claim physical-device performance.

## References
- Official course handout: Embedded AI and Edge Computing (24CS02HF), 2026–27 Even Semester, practical list and CO mapping, pp. 24–25.
- Google Colab FAQ: https://research.google.com/colaboratory/faq.html
- TensorFlow Lite converter: https://www.tensorflow.org/api_docs/python/tf/lite/TFLiteConverter
- Random Forest: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- SVM: https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
- StandardScaler: https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
- Python elapsed-time clock: https://docs.python.org/3/library/time.html#time.perf_counter