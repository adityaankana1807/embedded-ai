# Experiment 07 — Virtual DHT11 temperature and humidity monitoring

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Interface a DHT11 sensor with Raspberry Pi and acquire temperature and humidity data for intelligent environmental monitoring.

## Theory and simulation assumptions
Emulate the DHT11 data interface as paired temperature (°C) and relative humidity (%) samples with a virtual 2 s interval. A checksum/error flag and plausible ranges determine whether a record is valid. A threshold policy reports HIGH when temperature ≥30 or humidity ≥70. The emulation does not reproduce electrical GPIO timing or a physical DHT11 protocol.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. What does DHT11 monitor?
2. What is relative humidity?
3. Why sample at specified intervals?
4. What is a checksum or validity flag?
5. Why should invalid data not be used for automatic decisions?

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
t = np.array([25,26,29,30,31,np.nan,28,27])
h = np.array([55,60,71,69,74,65,85,62])
ok = [True,True,True,True,True,False,False,True]
seconds = np.arange(len(t))*2
valid = []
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
plt.tight_layout(); plt.show()
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import numpy as np` | Import array and finite-value checking functions. |
| 2 | `import matplotlib.pyplot as plt` | Import plotting functions for the two sensor streams. |
| 3 | `t = np.array([25,26,29,30,31,np.nan,28,27])` | Define eight virtual temperature readings in degrees Celsius. |
| 4 | `h = np.array([55,60,71,69,74,65,85,62])` | Define the paired relative humidity values in percent. |
| 5 | `ok = [True,True,True,True,True,False,False,True]` | Simulate status flags from the sensor acquisition layer. |
| 6 | `seconds = np.arange(len(t))*2` | Create a virtual time axis spaced by two seconds. |
| 7 | `valid = []` | Store accepted records for a later quality calculation. |
| 8 | `for sec,temp,rh,flag in zip(seconds,t,h,ok):` | Read simulated samples and validity flags together. |
| 9 | `    good = flag and np.isfinite(temp) and np.isfinite(rh) and 0<=rh<=100` | Reject flagged, missing or physically impossible humidity data. |
| 10 | `    valid.append(good)` | Record whether the acquisition passed validation. |
| 11 | `    state = 'FAULT' if not good else ('HIGH' if temp>=30 or rh>=70 else 'NORMAL')` | Apply a classroom environmental threshold only to valid data. |
| 12 | `    print(sec,temp,rh,flag,state)` | Print virtual time, environmental readings and decision. |
| 13 | `print('valid fraction',np.mean(valid))` | Compute the proportion of usable sensor records. |
| 14 | `fig,ax = plt.subplots(2,1,sharex=True)` | Create separate charts to avoid mixing temperature and humidity units. |
| 15 | `ax[0].plot(seconds,np.where(valid,t,np.nan),'o-')` | Plot accepted temperatures, leaving gaps at faults. |
| 16 | `ax[0].set_ylabel('temperature (°C)')` | Label the first chart. |
| 17 | `ax[1].plot(seconds,np.where(valid,h,np.nan),'o-')` | Plot accepted humidity readings. |
| 18 | `ax[1].set_ylabel('humidity (%)'); ax[1].set_xlabel('virtual time (s)')` | Label units and virtual time. |
| 19 | `plt.tight_layout(); plt.show()` | Display both sensor traces. |

## Observation record

| Time (s) | Temp (°C) | RH (%) | Valid? | Decision |
| --- | --- | --- | --- | --- |
| 0 | 25 | 55 |  |  |
| 4 | 29 | 71 |  |  |
| 6 | 30 | 69 |  |  |
| 10 | missing | 65 |  |  |
| 12 | 28 | 85 |  |  |

## Interpretation and analysis
1. Calculate the valid-record fraction.
2. Identify threshold-triggered alerts and distinguish them from faults.
3. Explain how virtual time differs from measuring GPIO or DHT11 timing.

## Post-lab activities
1. Simulate a sequence of ten readings containing values below 0% and above 100% RH; verify invalid samples are rejected.
2. Add a moving average over the last three valid temperatures and compare alert behavior.

## Viva practice
1. What is RH?
2. Why use a status flag?
3. What is virtual sampling?
4. What is NaN?
5. Would this program configure physical Raspberry Pi GPIO?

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