# Experiment 08 — Virtual ultrasonic distance acquisition with Arduino

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Configure an ultrasonic sensor with Arduino and acquire distance measurements for intelligent obstacle detection.

## Theory and simulation assumptions
A trigger/echo sensor measures elapsed round-trip acoustic travel time. At an assumed sound speed of 343 m/s, d(cm) = pulse duration (µs) × 0.0343 / 2. The divisor two accounts for outward and return travel. Virtual pulse durations replace Arduino timer reads; missing echoes are marked invalid. Constant sound speed and ideal echoes simplify the model.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. How does ultrasonic ranging work?
2. Why divide travel distance by two?
3. What units are used for echo duration?
4. What is a timeout?
5. Why may temperature affect ultrasonic ranging?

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
echo = np.array([6000,3000,1500,1100,500,np.nan,0])
speed = 0.0343
valid = np.isfinite(echo) & (echo>0)
dist = np.where(valid,echo*speed/2,np.nan)
for i,(pulse,d) in enumerate(zip(echo,dist)):
    cmd = 'FAULT' if not np.isfinite(d) else ('OBSTACLE' if d<25 else 'CLEAR')
    print(i,pulse,round(d,2),cmd)
plt.plot(dist,'o-',label='virtual range')
plt.axhline(25,ls='--',label='obstacle boundary')
plt.xlabel('sample'); plt.ylabel('distance (cm)')
plt.legend(); plt.show()
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import numpy as np` | Import math and arrays to emulate pulse data. |
| 2 | `import matplotlib.pyplot as plt` | Import plotting functions. |
| 3 | `echo = np.array([6000,3000,1500,1100,500,np.nan,0])` | Create virtual echo durations in microseconds, with two invalid values. |
| 4 | `speed = 0.0343` | Convert the assumed 343 m/s sound speed into cm per microsecond. |
| 5 | `valid = np.isfinite(echo) & (echo>0)` | Accept only finite, positive pulse durations. |
| 6 | `dist = np.where(valid,echo*speed/2,np.nan)` | Apply the round-trip distance formula to valid echoes. |
| 7 | `for i,(pulse,d) in enumerate(zip(echo,dist)):` | Iterate through paired pulse and converted distance readings. |
| 8 | `    cmd = 'FAULT' if not np.isfinite(d) else ('OBSTACLE' if d<25 else 'CLEAR')` | Flag invalid readings and classify valid distances using a 25 cm threshold. |
| 9 | `    print(i,pulse,round(d,2),cmd)` | Print duration, distance rounded to two decimals and obstacle state. |
| 10 | `plt.plot(dist,'o-',label='virtual range')` | Display calculated range by sample. |
| 11 | `plt.axhline(25,ls='--',label='obstacle boundary')` | Show the threshold for an obstacle. |
| 12 | `plt.xlabel('sample'); plt.ylabel('distance (cm)')` | Label the chart and measurement units. |
| 13 | `plt.legend(); plt.show()` | Display the distance plot. |

## Observation record

| Pulse (µs) | Calculated distance (cm) | Valid? | Obstacle decision |
| --- | --- | --- | --- |
| 6000 |  |  |  |
| 1500 |  |  |  |
| 1100 |  |  |  |
| 500 |  |  |  |
| missing |  |  |  |
| 0 |  |  |  |

## Interpretation and analysis
1. Manually compute the distance from 1500 µs and compare it with the code.
2. Explain why a timeout must not be converted into a valid zero-distance reading.
3. Discuss one assumption made by the virtual echo model.

## Post-lab activities
1. Compare calculated distances with sound speed assumptions 331, 343 and 355 m/s for the same pulses.
2. Generate noisy pulse durations around the obstacle boundary and test median filtering across three valid echoes.

## Viva practice
1. What is echo duration?
2. What is the conversion factor 0.0343?
3. What is a round trip?
4. Why check valid inputs?
5. What work remains for a real Arduino interface?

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