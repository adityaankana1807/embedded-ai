# Experiment 04 — Lightweight neural network with full INT8 TensorFlow Lite quantization

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Implement a lightweight Neural Network and optimize it using TensorFlow Lite INT8 quantization for edge-device deployment.

## Theory and simulation assumptions
A dense neural network learns a binary decision from four synthetic inputs. Compare identical trained weights converted to FP32 and full-integer INT8 TensorFlow Lite files. Calibration uses training samples only. Quantization maps real values r to q = clip(round(r/s + z), −128, 127), where s is scale and z is zero-point. Model file bytes measure serialization, not peak RAM; results are host-side only. TensorFlow must be available.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. What is a dense neural network?
2. What does INT8 mean?
3. What is a representative dataset used for?
4. Why keep test data separate from calibration data?
5. What trade-off may arise when reducing precision?

## Algorithm / flow
1. Prepare synthetic input or built-in data and the fixed assumptions.
2. Instantiate the model / policy or virtual sensor formula.
3. Execute the program with its original parameters.
4. Observe the console/plots, record the supplied metrics and calculate the requested quantities.
5. Modify one controlled variable in the post-lab, rerun and compare. Retain the original run.

## Full runnable Python program
```python
import numpy as np, tensorflow as tf
tf.keras.utils.set_random_seed(7)
rng = np.random.default_rng(7)
X = rng.uniform(-1,1,(800,4)).astype('float32')
y = (X[:,0]+X[:,1]-X[:,2]>0).astype('int32')
m = tf.keras.Sequential([tf.keras.Input((4,)),
    tf.keras.layers.Dense(16,activation='relu'),
    tf.keras.layers.Dense(2,activation='softmax')])
m.compile(optimizer='adam',loss='sparse_categorical_crossentropy')
m.fit(X[:600],y[:600],epochs=20,verbose=0)
m.export('/tmp/embedded_ai_saved_model')
def converter():
    return tf.lite.TFLiteConverter.from_saved_model('/tmp/embedded_ai_saved_model')
fp = converter().convert()
c = converter()
c.optimizations = [tf.lite.Optimize.DEFAULT]
c.representative_dataset = lambda: ([x[None,:]] for x in X[:200])
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
c.inference_input_type = c.inference_output_type = tf.int8
q = c.convert()
for label,buf in [('FP32',fp),('INT8',q)]:
    it = tf.lite.Interpreter(model_content=buf); it.allocate_tensors()
    inp,out = it.get_input_details()[0],it.get_output_details()[0]
    pred = []
    for v in X[600:]:
        a = v[None,:]
        if inp['dtype']==np.int8:
            s,z = inp['quantization']
            a = np.clip(np.rint(a/s+z),-128,127).astype('int8')
        it.set_tensor(inp['index'],a); it.invoke()
        pred.append(int(np.argmax(it.get_tensor(out['index']))))
    print(label,len(buf),'bytes',np.mean(np.array(pred)==y[600:]),inp['dtype'])
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import numpy as np, tensorflow as tf` | Load array operations and TensorFlow. |
| 2 | `tf.keras.utils.set_random_seed(7)` | Set training and random seeds for reproducibility. |
| 3 | `rng = np.random.default_rng(7)` | Initialize a repeatable data generator. |
| 4 | `X = rng.uniform(-1,1,(800,4)).astype('float32')` | Create 800 four-feature floating-point samples. |
| 5 | `y = (X[:,0]+X[:,1]-X[:,2]>0).astype('int32')` | Produce binary labels from a known synthetic rule. |
| 6 | `m = tf.keras.Sequential([tf.keras.Input((4,)),` | Define a four-feature network input. |
| 7 | `    tf.keras.layers.Dense(16,activation='relu'),` | Add a small nonlinear hidden layer with 16 neurons. |
| 8 | `    tf.keras.layers.Dense(2,activation='softmax')])` | Return probabilities for two classes. |
| 9 | `m.compile(optimizer='adam',loss='sparse_categorical_crossentropy')` | Set optimizer and classification loss for integer class labels. |
| 10 | `m.fit(X[:600],y[:600],epochs=20,verbose=0)` | Train on only the first 600 examples. |
| 11 | `m.export('/tmp/embedded_ai_saved_model')` | Export inference graph as a SavedModel for conversion. |
| 12 | `def converter():` | Create a fresh converter for each variant. |
| 13 | `    return tf.lite.TFLiteConverter.from_saved_model('/tmp/embedded_ai_saved_model')` | Read the same trained inference graph. |
| 14 | `fp = converter().convert()` | Convert to the floating-point TensorFlow Lite format. |
| 15 | `c = converter()` | Create the independent INT8 conversion configuration. |
| 16 | `c.optimizations = [tf.lite.Optimize.DEFAULT]` | Enable optimization including post-training quantization. |
| 17 | `c.representative_dataset = lambda: ([x[None,:]] for x in X[:200])` | Supply 200 training samples with the required batch dimension. |
| 18 | `c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]` | Restrict supported operations to full-integer built-ins. |
| 19 | `c.inference_input_type = c.inference_output_type = tf.int8` | Require signed INT8 input and output tensors. |
| 20 | `q = c.convert()` | Produce the integer-quantized TensorFlow Lite model bytes. |
| 21 | `for label,buf in [('FP32',fp),('INT8',q)]:` | Evaluate the two serialized models separately. |
| 22 | `    it = tf.lite.Interpreter(model_content=buf); it.allocate_tensors()` | Create an interpreter and allocate its tensor buffers. |
| 23 | `    inp,out = it.get_input_details()[0],it.get_output_details()[0]` | Extract input/output tensor metadata and indices. |
| 24 | `    pred = []` | Prepare an empty list for test predictions. |
| 25 | `    for v in X[600:]:` | Iterate through the 200 untouched held-out inputs. |
| 26 | `        a = v[None,:]` | Add the batch dimension expected by the network. |
| 27 | `        if inp['dtype']==np.int8:` | Check whether the runtime requires integer input. |
| 28 | `            s,z = inp['quantization']` | Read input scale and zero-point rather than guessing them. |
| 29 | `            a = np.clip(np.rint(a/s+z),-128,127).astype('int8')` | Apply quantization with rounding and saturation. |
| 30 | `        it.set_tensor(inp['index'],a); it.invoke()` | Copy input data and execute one inference. |
| 31 | `        pred.append(int(np.argmax(it.get_tensor(out['index']))))` | Select largest output; positive per-tensor scale preserves ordering. |
| 32 | `    print(label,len(buf),'bytes',np.mean(np.array(pred)==y[600:]),inp['dtype'])` | Print model size, held-out accuracy and input type. |

## Observation record

| Format | File bytes | Accuracy | Input dtype | Size change (%) |
| --- | --- | --- | --- | --- |
| FP32 |  |  |  |  |
| INT8 |  |  |  |  |

## Interpretation and analysis
1. Calculate size reduction = 100 × (FP32 bytes − INT8 bytes) / FP32 bytes.
2. Compare test accuracies; discuss any loss or improvement without assuming INT8 always wins.
3. Explain why an INT8 file alone does not establish MCU compatibility or actual memory usage.

## Post-lab activities
1. Change hidden layer width from 16 to 32 and repeat both conversions; compare accuracy and size.
2. Try representative dataset sizes 20 and 200; compare INT8 results while keeping test inputs unchanged.

## Viva practice
1. What is post-training quantization?
2. Why is calibration necessary?
3. What are scale and zero-point?
4. What does allocate_tensors do?
5. Why is file size not peak RAM?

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