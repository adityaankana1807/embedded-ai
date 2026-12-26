# Experiment 02 — Intelligent temperature monitoring

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Monitor temperature using a sensor and make intelligent decisions based on temperature conditions.

## Theory and simulation assumptions
A virtual temperature sensor supplies values in °C. An edge policy switches a virtual fan ON at 30 °C or higher and OFF at 27 °C or lower; in between, it preserves the previous state. This hysteresis limits switching near the upper threshold. Missing/invalid readings are flagged instead of treated as measured temperature. This is decision logic, not learned AI or a physical fan.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. What is a sensor reading?
2. What is an edge decision?
3. Why can a single threshold cause chatter?
4. How does hysteresis work?
5. How should a missing reading be represented?

## Algorithm / flow
1. Prepare synthetic input or built-in data and the fixed assumptions.
2. Instantiate the model / policy or virtual sensor formula.
3. Execute the program with its original parameters.
4. Observe the console/plots, record the supplied metrics and calculate the requested quantities.
5. Modify one controlled variable in the post-lab, rerun and compare. Retain the original run.

## Full runnable Python program
```python
import numpy as np
import matplotlib.pyplot as plt
temp = np.array([25,28,30,31,29,28,27,26,np.nan,32,29,27])
on, off = 30, 27
fan = False
states = []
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
plt.axhline(off,ls=':',label='OFF threshold')
plt.legend(); plt.xlabel('sample'); plt.show()
plt.step(range(len(states)),states,where='post')
plt.yticks([0,1],['OFF','ON']); plt.show()
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import numpy as np` | Use NumPy to represent and validate temperature readings. |
| 2 | `import matplotlib.pyplot as plt` | Import plotting functions for the temperature and state traces. |
| 3 | `temp = np.array([25,28,30,31,29,28,27,26,np.nan,32,29,27])` | Define a reproducible virtual sensor sequence including a missing sample. |
| 4 | `on, off = 30, 27` | Set separate ON and OFF temperatures in degrees Celsius. |
| 5 | `fan = False` | Assume the fan starts in the OFF state. |
| 6 | `states = []` | Prepare a list for the output state at every time step. |
| 7 | `for i,t in enumerate(temp):` | Read each simulated sample with its index. |
| 8 | `    if not np.isfinite(t):` | Check for a missing or non-finite measurement. |
| 9 | `        print(i,'SENSOR ERROR: hold previous state')` | Flag the error without inventing a temperature. |
| 10 | `    elif t >= on:` | Test whether the high threshold is reached. |
| 11 | `        fan = True` | Switch the virtual fan on. |
| 12 | `    elif t <= off:` | Test whether the lower threshold is reached. |
| 13 | `        fan = False` | Switch the virtual fan off. |
| 14 | `    states.append(int(fan))` | Record ON as 1 and OFF as 0. |
| 15 | `    print(i,t,'ON' if fan else 'OFF')` | Show the input and edge decision. |
| 16 | `plt.plot(temp,'o-',label='temperature (°C)')` | Plot the virtual temperature trace. |
| 17 | `plt.axhline(on,ls='--',label='ON threshold')` | Display the upper threshold. |
| 18 | `plt.axhline(off,ls=':',label='OFF threshold')` | Display the lower threshold. |
| 19 | `plt.legend(); plt.xlabel('sample'); plt.show()` | Label and display the sensor plot. |
| 20 | `plt.step(range(len(states)),states,where='post')` | Visualize the virtual actuator state. |
| 21 | `plt.yticks([0,1],['OFF','ON']); plt.show()` | Mark the binary states and show the plot. |

## Observation record

| Sample | Temperature (°C) | Previous state | Decision | Reason |
| --- | --- | --- | --- | --- |
| 2 | 30 |  |  |  |
| 4 | 29 |  |  |  |
| 6 | 27 |  |  |  |
| 8 | missing |  |  |  |
| 9 | 32 |  |  |  |

## Interpretation and analysis
1. Identify ON and OFF transitions and count the number of switches.
2. Explain why 29 °C can produce different outcomes at different times.
3. Explain why holding state on missing data is a classroom assumption, not a validated safety policy.

## Post-lab activities
1. Replace hysteresis with a single 30 °C threshold and compare transitions for [29,30,29,30,29,30].
2. Add three consecutive invalid readings and design an explicit fault-state rule; justify the policy.

## Viva practice
1. What is hysteresis?
2. Why use np.isfinite?
3. What does enumerate return?
4. Why is this not a trained ML classifier?
5. How would noisy real readings affect the design?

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