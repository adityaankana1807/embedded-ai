# Experiment 03 — Distance-based obstacle detection and local navigation

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Detect obstacles using distance sensor readings and make navigation decisions locally on an embedded device.

## Theory and simulation assumptions
A simulated forward distance sensor reports centimeters. Local navigation uses three bands: below 20 cm STOP; from 20 to below 50 cm SLOW; at least 50 cm FORWARD. Invalid distances cause STOP with a warning. Processing is virtual; no robot moves. The thresholds are classroom assumptions, not calibrated stopping distances.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. What is obstacle detection?
2. What is a distance measurement in cm?
3. Why decide locally instead of waiting for a cloud reply?
4. What is a threshold-based controller?
5. Why should non-finite or negative readings be handled explicitly?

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
d = np.array([80,55,49,30,20,19,8,60,np.nan,-5,100])
def decide(x):
    if not np.isfinite(x) or x <= 0:
        return 'FAULT-STOP'
    if x < 20:
        return 'STOP'
    if x < 50:
        return 'SLOW'
    return 'FORWARD'
commands = [decide(x) for x in d]
for i,(x,cmd) in enumerate(zip(d,commands)):
    print(i,x,cmd)
plt.plot(d,'o-',label='virtual distance')
plt.axhline(20,ls='--',color='red',label='stop threshold')
plt.axhline(50,ls=':',label='slow threshold')
plt.xlabel('sample'); plt.ylabel('distance (cm)')
plt.legend(); plt.show()
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import numpy as np` | Import numeric helpers for validation and data arrays. |
| 2 | `import matplotlib.pyplot as plt` | Import plotting functions. |
| 3 | `d = np.array([80,55,49,30,20,19,8,60,np.nan,-5,100])` | Generate near, far, boundary and invalid virtual readings. |
| 4 | `def decide(x):` | Define a function that receives a single distance. |
| 5 | `    if not np.isfinite(x) or x <= 0:` | Detect missing, non-finite and non-positive inputs. |
| 6 | `        return 'FAULT-STOP'` | Return a virtual fault stop command. |
| 7 | `    if x < 20:` | Test the critical near-obstacle range. |
| 8 | `        return 'STOP'` | Return the stop decision without sending motor signals. |
| 9 | `    if x < 50:` | Test the caution range after excluding critical obstacles. |
| 10 | `        return 'SLOW'` | Return a low-speed virtual command. |
| 11 | `    return 'FORWARD'` | The remaining valid distances are classified as clear. |
| 12 | `commands = [decide(x) for x in d]` | Apply the local policy to all sensor samples. |
| 13 | `for i,(x,cmd) in enumerate(zip(d,commands)):` | Pair each input with its output and sample index. |
| 14 | `    print(i,x,cmd)` | Print the simulated navigation log. |
| 15 | `plt.plot(d,'o-',label='virtual distance')` | Plot distance vs sample index. |
| 16 | `plt.axhline(20,ls='--',color='red',label='stop threshold')` | Draw the critical distance boundary. |
| 17 | `plt.axhline(50,ls=':',label='slow threshold')` | Draw the clear-path threshold. |
| 18 | `plt.xlabel('sample'); plt.ylabel('distance (cm)')` | Label axes with their physical units. |
| 19 | `plt.legend(); plt.show()` | Show the input trace and thresholds. |

## Observation record

| Sample | Distance (cm) | Valid? | Command | Reason |
| --- | --- | --- | --- | --- |
| 2 | 49 |  |  |  |
| 4 | 20 |  |  |  |
| 5 | 19 |  |  |  |
| 8 | missing |  |  |  |
| 9 | -5 |  |  |  |

## Interpretation and analysis
1. Verify the decisions at exactly 20 cm and exactly 50 cm.
2. Explain how a timeout differs from a valid long distance.
3. State why the policy is not evidence of collision avoidance in a real robot.

## Post-lab activities
1. Add a left and right virtual distance input; define TURN LEFT/RIGHT when the path ahead is blocked.
2. Test a fluctuating sequence [19,21,19,21] and add a hysteresis or consecutive-sample rule.

## Viva practice
1. What are local navigation decisions?
2. Why check errors first?
3. What does zip do?
4. What is a boundary case?
5. Why might speed affect a real stopping threshold?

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