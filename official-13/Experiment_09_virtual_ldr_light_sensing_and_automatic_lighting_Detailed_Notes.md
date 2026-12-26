# Experiment 09 — Virtual LDR light sensing and automatic lighting

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Incorporate a Light Dependent Resistor (LDR) with Arduino and acquire light intensity data to automatically control lighting conditions.

## Theory and simulation assumptions
An LDR becomes less resistive when illumination increases. Assume a voltage divider with LDR connected to 5 V and a 10 kΩ fixed resistor to ground: Vout=5×Rfixed/(RLDR+Rfixed). Simulate an ideal 10-bit ADC: count = round(1023×Vout/5). In this orientation a brighter environment produces more counts. Turn the virtual lamp ON for counts below 300, OFF above 500, otherwise hold state. Resistances are synthetic rather than calibrated lux.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. What is an LDR?
2. What is a voltage divider?
3. What does 10-bit ADC resolution mean?
4. Why is the circuit orientation important?
5. What is hysteresis in automatic lighting?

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
ldr = np.array([90000,40000,25000,15000,9000,4000,2000,12000,35000])
fixed, vcc = 10000, 5.0
vout = vcc*fixed/(ldr+fixed)
adc = np.rint(vout/vcc*1023).astype(int)
lamp = False
states = []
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

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import numpy as np` | Import arrays and mathematical operations. |
| 2 | `import matplotlib.pyplot as plt` | Import plotting utilities. |
| 3 | `ldr = np.array([90000,40000,25000,15000,9000,4000,2000,12000,35000])` | Define simulated LDR resistance values in ohms. |
| 4 | `fixed, vcc = 10000, 5.0` | Set the fixed resistor and supply voltage assumptions. |
| 5 | `vout = vcc*fixed/(ldr+fixed)` | Calculate ideal divider output; LDR is on the supply side. |
| 6 | `adc = np.rint(vout/vcc*1023).astype(int)` | Quantize the voltage to an ideal ten-bit ADC count. |
| 7 | `lamp = False` | Start with the virtual lamp OFF. |
| 8 | `states = []` | Store the output state for every light sample. |
| 9 | `for i,n in enumerate(adc):` | Evaluate each simulated ADC result. |
| 10 | `    if n<300: lamp=True` | Switch the lamp on when the reading indicates darkness. |
| 11 | `    elif n>500: lamp=False` | Switch the lamp off in brighter conditions. |
| 12 | `    states.append(int(lamp))` | Retain the current binary state for the plot. |
| 13 | `    print(i,ldr[i],round(vout[i],3),n,'ON' if lamp else 'OFF')` | Print resistance, voltage, ADC count and output. |
| 14 | `plt.plot(adc,'o-',label='ADC count')` | Plot the simulated analog-to-digital output. |
| 15 | `plt.axhline(300,ls='--'); plt.axhline(500,ls=':')` | Display the two switching thresholds. |
| 16 | `plt.ylabel('ADC count'); plt.legend(); plt.show()` | Label and display the ADC trace. |
| 17 | `plt.step(range(len(states)),states,where='post')` | Visualize lamp switching over samples. |
| 18 | `plt.yticks([0,1],['OFF','ON']); plt.show()` | Display the binary virtual actuator state. |

## Observation record

| Sample | LDR (Ω) | Vout (V) | ADC count | Lamp state |
| --- | --- | --- | --- | --- |
| 0 | 90000 |  |  |  |
| 2 | 25000 |  |  |  |
| 4 | 9000 |  |  |  |
| 6 | 2000 |  |  |  |
| 8 | 35000 |  |  |  |

## Interpretation and analysis
1. Calculate Vout and expected ADC count for 10 kΩ LDR.
2. Explain why the lamp state may remain unchanged in the 300–500 count band.
3. Discuss why resistance values are not a lux calibration.

## Post-lab activities
1. Reverse the divider orientation in the formula and redesign the decision thresholds for the resulting count direction.
2. Simulate resistor values spanning the switching range; compare a single threshold and hysteresis.

## Viva practice
1. What is an ADC?
2. Why 1023 rather than 1024 for maximum count?
3. What does np.rint do?
4. What direction does Vout change when LDR resistance falls?
5. Why does Colab not configure a real Arduino pin?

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