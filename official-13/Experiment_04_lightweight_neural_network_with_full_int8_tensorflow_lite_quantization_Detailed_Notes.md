# Experiment 04 — Lightweight neural network with full INT8 TensorFlow Lite quantization

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Implement a lightweight Neural Network and optimize it using TensorFlow Lite INT8 quantization for edge-device deployment.

## 2. What students will learn
Inspect input/output dtype, scales, zero points, saturation counts, actual serialized bytes and prediction disagreements. TensorFlow runtime is required; failed conversion must be reported.

## 3. Background theory: Post-training quantization and edge resource trade-offs
A dense neural network learns a binary decision from four synthetic inputs. Compare identical trained weights converted to FP32 and full-integer INT8 TensorFlow Lite files. Calibration uses training samples only. Quantization maps real values r to q = clip(round(r/s + z), −128, 127), where s is scale and z is zero-point. Model file bytes measure serialization, not peak RAM; results are host-side only. TensorFlow must be available.

A small dense network transforms a 4-feature input through a hidden layer and two output scores. Full-integer post-training quantization uses representative training samples to estimate numeric ranges; the interpreter stores input tensor dtype, scale and zero-point. Conversion may introduce rounding or clipping errors.

**Mathematical interpretation and worked example:** q = clip(round(r/s + z),−128,127), where r is a real value, s is a positive scale and z is a zero-point. Approximate dequantization r̂=(q−z)s. For scale 0.02, zero-point −3 and real 0.4, q=17 and reconstructed value is 0.4. Actual .tflite file bytes include metadata and are not peak RAM.

**Operational flow:**  
```text
Synthetic data → train FP32 network → export → float and INT8 conversion → identical test examples → accuracy, sizes, timing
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

**Experiment 04 only:** A compatible TensorFlow/Keras 3 environment with TensorFlow Lite conversion APIs is required. If TensorFlow is missing, install a compatible TensorFlow version in Colab and restart the runtime. Full integer conversion must succeed; do not fabricate output. The code is syntax-checked locally but execution is not confirmed there because TensorFlow is absent.

## 5. Advanced pre-lab questions (before running)
1. For a 4-input, 16-unit hidden and 2-output dense network, derive its number of weights and biases. Estimate raw FP32 and INT8 weight storage, excluding metadata.
2. Using scale 0.02 and zero-point −3, calculate the clipped INT8 code for r = −1.0, 0.0 and 3.0. Dequantize each and discuss saturation.
3. Explain why representative calibration samples must cover the application input distribution and must not include the held-out test set.
4. Differentiate full-integer INT8, dynamic-range quantization and FP32 inference. Identify which tensor properties you would inspect to verify full-integer I/O.
5. Explain why a fourfold reduction in weight bytes does not necessarily yield fourfold file size or inference speed improvements.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_04_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_04_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
12. `output_dir.mkdir(parents=True,exist_ok=True)` — Create output folder if necessary; reruns reuse it.
13. `print('Python:',sys.version.split()[0],'NumPy:',np.__version__,'pandas:',pd.__version__,'scikit-learn:',sklearn.__version__)` — Report package versions for reproducible student records.
14. `print('Runtime output folder:',output_dir)` — Display where generated CSV and model files will be written.
15. `pd.set_option('display.max_columns',20)` — Allow informative observation tables without hiding too many columns.

**What to observe:** Check Python and library versions and note the output directory.

## Code cell 2 — Baseline implementation — step 1

Run this baseline block in order. It starts with `import numpy as np, tensorflow as tf` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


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
m.export(str(output_dir/'saved_model'))
```


### Line-by-line explanation

1. `import numpy as np, tensorflow as tf` — Load array operations and TensorFlow.
2. `tf.keras.utils.set_random_seed(7)` — Set training and random seeds for reproducibility.
3. `rng = np.random.default_rng(7)` — Initialize a repeatable data generator.
4. `X = rng.uniform(-1,1,(800,4)).astype('float32')` — Create 800 four-feature floating-point samples.
5. `y = (X[:,0]+X[:,1]-X[:,2]>0).astype('int32')` — Produce binary labels from a known synthetic rule.
6. `m = tf.keras.Sequential([tf.keras.Input((4,)),` — Define a four-feature network input.
7. `    tf.keras.layers.Dense(16,activation='relu'),` — Add a small nonlinear hidden layer with 16 neurons.
8. `    tf.keras.layers.Dense(2,activation='softmax')])` — Return probabilities for two classes.
9. `m.compile(optimizer='adam',loss='sparse_categorical_crossentropy')` — Set optimizer and classification loss for integer class labels.
10. `m.fit(X[:600],y[:600],epochs=20,verbose=0)` — Train on only the first 600 examples.
11. `m.export(str(output_dir/'saved_model'))` — Export inference graph as a SavedModel for conversion.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `def converter():` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
def converter():
    return tf.lite.TFLiteConverter.from_saved_model(str(output_dir/'saved_model'))
fp = converter().convert()
c = converter()
c.optimizations = [tf.lite.Optimize.DEFAULT]
c.representative_dataset = lambda: ([x[None,:]] for x in X[:200])
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
c.inference_input_type = c.inference_output_type = tf.int8
q = c.convert()
```


### Line-by-line explanation

1. `def converter():` — Create a fresh converter for each variant.
2. `    return tf.lite.TFLiteConverter.from_saved_model(str(output_dir/'saved_model'))` — Read the same trained inference graph.
3. `fp = converter().convert()` — Convert to the floating-point TensorFlow Lite format.
4. `c = converter()` — Create the independent INT8 conversion configuration.
5. `c.optimizations = [tf.lite.Optimize.DEFAULT]` — Enable optimization including post-training quantization.
6. `c.representative_dataset = lambda: ([x[None,:]] for x in X[:200])` — Supply 200 training samples with the required batch dimension.
7. `c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]` — Restrict supported operations to full-integer built-ins.
8. `c.inference_input_type = c.inference_output_type = tf.int8` — Require signed INT8 input and output tensors.
9. `q = c.convert()` — Produce the integer-quantized TensorFlow Lite model bytes.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Baseline implementation — step 3

Run this baseline block in order. It starts with `for label,buf in [('FP32',fp),('INT8',q)]:` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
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


### Line-by-line explanation

1. `for label,buf in [('FP32',fp),('INT8',q)]:` — Evaluate the two serialized models separately.
2. `    it = tf.lite.Interpreter(model_content=buf); it.allocate_tensors()` — Create an interpreter and allocate its tensor buffers.
3. `    inp,out = it.get_input_details()[0],it.get_output_details()[0]` — Extract input/output tensor metadata and indices.
4. `    pred = []` — Prepare an empty list for test predictions.
5. `    for v in X[600:]:` — Iterate through the 200 untouched held-out inputs.
6. `        a = v[None,:]` — Add the batch dimension expected by the network.
7. `        if inp['dtype']==np.int8:` — Check whether the runtime requires integer input.
8. `            s,z = inp['quantization']` — Read input scale and zero-point rather than guessing them.
9. `            a = np.clip(np.rint(a/s+z),-128,127).astype('int8')` — Apply quantization with rounding and saturation.
10. `        it.set_tensor(inp['index'],a); it.invoke()` — Copy input data and execute one inference.
11. `        pred.append(int(np.argmax(it.get_tensor(out['index']))))` — Select largest output; positive per-tensor scale preserves ordering.
12. `    print(label,len(buf),'bytes',np.mean(np.array(pred)==y[600:]),inp['dtype'])` — Print model size, held-out accuracy and input type.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 5 — Inspect quantized tensor metadata and inference behaviour

Evaluate the exact same held-out inputs through existing FP32 and INT8 buffers. The inference helper explicitly checks input type, scale and zero-point and records host inference time.


```python
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
def evaluate_tflite(model_bytes, model_name, features, targets):
    interpreter = tf.lite.Interpreter(model_content=model_bytes)
    interpreter.allocate_tensors()
    in_detail = interpreter.get_input_details()[0]
    out_detail = interpreter.get_output_details()[0]
    predicted, elapsed, saturated = [], [], []
    for row in features:
        vector = row[None,:].astype('float32')
        if in_detail['dtype']==np.int8:
            scale, zero = in_detail['quantization']
            assert scale > 0
            raw = np.rint(vector/scale + zero)
            saturated.append(int(np.sum((raw < -128) | (raw > 127))))
            vector = np.clip(raw,-128,127).astype('int8')
        else:
            saturated.append(0)
        interpreter.set_tensor(in_detail['index'],vector)
        tick = time.perf_counter_ns()
        interpreter.invoke()
        elapsed.append((time.perf_counter_ns()-tick)/1e6)
        score = interpreter.get_tensor(out_detail['index'])[0]
        if out_detail['dtype']==np.int8:
            out_scale,out_zero = out_detail['quantization']
            score = (score.astype('float32')-out_zero)*out_scale
        predicted.append(int(np.argmax(score)))
    detail = pd.DataFrame({'target':targets,'prediction':predicted,'invoke_ms':elapsed,'saturated_input_values':saturated})
    detail['variant'] = model_name
    info = {'variant':model_name,'bytes':len(model_bytes),'accuracy':float(np.mean(detail.target==detail.prediction)),'median_invoke_ms':float(np.median(elapsed[1:])),'p95_invoke_ms':float(np.percentile(elapsed[1:],95)),'input_dtype':str(in_detail['dtype']),'output_dtype':str(out_detail['dtype']),'input_quantization':str(in_detail['quantization']),'output_quantization':str(out_detail['quantization']),'saturated_values':sum(saturated)}
    return detail, info
fp_detail, fp_summary = evaluate_tflite(fp,'FP32',X[600:],y[600:])
int_detail, int_summary = evaluate_tflite(q,'INT8',X[600:],y[600:])
results = pd.concat([fp_detail,int_detail],ignore_index=True)
summary = pd.DataFrame([fp_summary,int_summary])
print(summary.to_string(index=False))
assert 'int8' in int_summary['input_dtype'] and 'int8' in int_summary['output_dtype']
```


### Line-by-line explanation

1. `from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay` — Import classification reports and matrix plots.
2. `def evaluate_tflite(model_bytes, model_name, features, targets):` — Define a common inference protocol for a serialized model and fixed test set.
3. `    interpreter = tf.lite.Interpreter(model_content=model_bytes)` — Load the TensorFlow Lite interpreter from the in-memory model.
4. `    interpreter.allocate_tensors()` — Allocate input, output and intermediate runtime buffers.
5. `    in_detail = interpreter.get_input_details()[0]` — Retrieve the first input tensor's dtype, shape and quantization metadata.
6. `    out_detail = interpreter.get_output_details()[0]` — Retrieve the output tensor metadata.
7. `    predicted, elapsed, saturated = [], [], []` — Collect class predictions, host timings and input saturation counts.
8. `    for row in features:` — Evaluate one held-out example per inference.
9. `        vector = row[None,:].astype('float32')` — Add the expected batch dimension and ensure the FP32 representation.
10. `        if in_detail['dtype']==np.int8:` — Apply integer conversion only for the INT8 model.
11. `            scale, zero = in_detail['quantization']` — Obtain the actual input calibration parameters.
12. `            assert scale > 0` — Reject invalid quantization metadata before dividing.
13. `            raw = np.rint(vector/scale + zero)` — Map real feature values to rounded integer codes.
14. `            saturated.append(int(np.sum((raw < -128) | (raw > 127))))` — Count values that require clipping to INT8 limits.
15. `            vector = np.clip(raw,-128,127).astype('int8')` — Saturate to the representable range and cast to the required dtype.
16. `        else:` — Treat the float model separately.
17. `            saturated.append(0)` — No integer input clipping applies to FP32.
18. `        interpreter.set_tensor(in_detail['index'],vector)` — Copy one prepared input into the allocated interpreter tensor.
19. `        tick = time.perf_counter_ns()` — Begin the host invoke-only timing.
20. `        interpreter.invoke()` — Execute TFLite inference.
21. `        elapsed.append((time.perf_counter_ns()-tick)/1e6)` — Convert elapsed wall-clock duration to milliseconds.
22. `        score = interpreter.get_tensor(out_detail['index'])[0]` — Read the model output for the single sample.
23. `        if out_detail['dtype']==np.int8:` — Identify an integer-quantized output.
24. `            out_scale,out_zero = out_detail['quantization']` — Read the output scale and zero-point.
25. `            score = (score.astype('float32')-out_zero)*out_scale` — Dequantize into approximate real scores.
26. `        predicted.append(int(np.argmax(score)))` — Convert the largest class score into a class index.
27. `    detail = pd.DataFrame({'target':targets,'prediction':predicted,'invoke_ms':elapsed,'saturated_input_values':saturated})` — Build a per-sample evaluation table.
28. `    detail['variant'] = model_name` — Label all observations with their model variant.
29. `    info = {'variant':model_name,'bytes':len(model_bytes),'accuracy':float(np.mean(detail.target==detail.prediction)),'median_invoke_ms':float(np.median(elapsed[1:])),'p95_invoke_ms':float(np.percentile(elapsed[1:],95)),'input_dtype':str(in_detail['dtype']),'output_dtype':str(out_detail['dtype']),'input_quantization':str(in_detail['quantization']),'output_quantization':str(out_detail['quantization']),'saturated_values':sum(saturated)}` — Summarize accuracy, size, metadata and warmed host invoke latency (excluding first call).
30. `    return detail, info` — Return the full evaluation table and compact metrics.
31. `fp_detail, fp_summary = evaluate_tflite(fp,'FP32',X[600:],y[600:])` — Run the float model through the controlled evaluation helper.
32. `int_detail, int_summary = evaluate_tflite(q,'INT8',X[600:],y[600:])` — Run the quantized model on exactly the same test samples.
33. `results = pd.concat([fp_detail,int_detail],ignore_index=True)` — Combine per-sample observations for export and comparison.
34. `summary = pd.DataFrame([fp_summary,int_summary])` — Build the model-level comparison table.
35. `print(summary.to_string(index=False))` — Inspect tensor types, accuracy and actual serialized sizes.
36. `assert 'int8' in int_summary['input_dtype'] and 'int8' in int_summary['output_dtype']` — Verify that the converted artifact accepts and produces signed integer tensors.

**What to observe:** Actual bytes and held-out accuracy depend on the trained model and TensorFlow version. Inspect full-integer input/output metadata and report any failed conversion.

## Code cell 6 — Analyze disagreements and save actual model artifacts

A small change in classification may be hidden by similar aggregate accuracy. Compare specific examples and visualize measured host-side inference. Export the generated TFLite files to the runtime only.


```python
comparison = pd.DataFrame({'target':y[600:],'fp32':fp_detail.prediction,'int8':int_detail.prediction})
comparison['disagree'] = comparison.fp32 != comparison.int8
print('Disagreement count:',int(comparison.disagree.sum()))
print(comparison[comparison.disagree].head(12).to_string(index=False))
print('File reduction (%):',100*(1-len(q)/len(fp)))
fig,axes = plt.subplots(1,2,figsize=(9,4))
for ax, name, detail in zip(axes,['FP32','INT8'],[fp_detail,int_detail]):
    cm = confusion_matrix(detail.target,detail.prediction,labels=[0,1])
    ConfusionMatrixDisplay(cm,display_labels=[0,1]).plot(ax=ax,colorbar=False,cmap='Blues')
    ax.set_title(name)
plt.tight_layout(); plt.show()
fig,axes=plt.subplots(1,2,figsize=(9,3.5))
axes[0].bar(summary.variant,summary.bytes)
axes[0].set_ylabel('Serialized bytes')
axes[1].bar(summary.variant,summary.median_invoke_ms)
axes[1].set_ylabel('Host median invoke (ms)')
plt.tight_layout(); plt.show()
(output_dir/'model_fp32.tflite').write_bytes(fp)
(output_dir/'model_int8.tflite').write_bytes(q)
comparison.to_csv(output_dir/'prediction_comparison.csv',index=False)
```


### Line-by-line explanation

1. `comparison = pd.DataFrame({'target':y[600:],'fp32':fp_detail.prediction,'int8':int_detail.prediction})` — Align predictions by test-example order.
2. `comparison['disagree'] = comparison.fp32 != comparison.int8` — Identify samples where the two variants select different classes.
3. `print('Disagreement count:',int(comparison.disagree.sum()))` — Count changes in decision rather than inferring equivalence from accuracy alone.
4. `print(comparison[comparison.disagree].head(12).to_string(index=False))` — Inspect representative disagreements.
5. `print('File reduction (%):',100*(1-len(q)/len(fp)))` — Calculate the measured serialized-file reduction relative to FP32.
6. `fig,axes = plt.subplots(1,2,figsize=(9,4))` — Allocate a confusion plot for each model.
7. `for ax, name, detail in zip(axes,['FP32','INT8'],[fp_detail,int_detail]):` — Use aligned model names and test results.
8. `    cm = confusion_matrix(detail.target,detail.prediction,labels=[0,1])` — Compute actual-versus-predicted class counts.
9. `    ConfusionMatrixDisplay(cm,display_labels=[0,1]).plot(ax=ax,colorbar=False,cmap='Blues')` — Render the model's confusion matrix.
10. `    ax.set_title(name)` — Identify the tested format.
11. `plt.tight_layout(); plt.show()` — Show both confusion matrices.
12. `fig,axes=plt.subplots(1,2,figsize=(9,3.5))` — Create separate scales for model bytes and latency.
13. `axes[0].bar(summary.variant,summary.bytes)` — Plot actual TFLite file sizes.
14. `axes[0].set_ylabel('Serialized bytes')` — Indicate storage rather than RAM.
15. `axes[1].bar(summary.variant,summary.median_invoke_ms)` — Plot host invoke-only timing.
16. `axes[1].set_ylabel('Host median invoke (ms)')` — Label timing scope and units honestly.
17. `plt.tight_layout(); plt.show()` — Display the comparative charts.
18. `(output_dir/'model_fp32.tflite').write_bytes(fp)` — Persist the actual floating-point model buffer under the local runtime output folder.
19. `(output_dir/'model_int8.tflite').write_bytes(q)` — Persist the actual full-integer model buffer.
20. `comparison.to_csv(output_dir/'prediction_comparison.csv',index=False)` — Export per-input paired class predictions for student analysis.

**What to observe:** Compare file bytes, accuracy and disagreements; the observed size and host speed do not establish MCU RAM usage or hardware latency.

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

All code cells passed a syntax check. TensorFlow was unavailable in the local validation environment, so no conversion metrics or predictions are provided. Run the notebook in a compatible Colab runtime and use your actual outputs.

## Observation record (complete with actual values)
| Format | File bytes | Accuracy | Input dtype | Size change (%) |
| --- | --- | --- | --- | --- |
| FP32 |  |  |  |  |
| INT8 |  |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Calculate size reduction = 100 × (FP32 bytes − INT8 bytes) / FP32 bytes.
2. Compare test accuracies; discuss any loss or improvement without assuming INT8 always wins.
3. Explain why an INT8 file alone does not establish MCU compatibility or actual memory usage.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Train comparable architectures with 8, 16 and 32 hidden units using a fixed split. Convert each to FP32 and full-integer INT8, inspect interpreter dtype, scale and zero-point, record actual file bytes and held-out accuracy, and select a model under a stated size and accuracy constraint.
2. Keep one trained model fixed. Calibrate with 20 versus 200 representative samples and with a deliberately narrow-range subset. Measure accuracy and input saturation on the same untouched test set; explain the observed errors and limitations.

## Advanced viva voce
1. Why is rounding insufficient if input scale and zero-point are ignored?
2. What happens when a value exceeds the representable quantized range?
3. How do tensor metadata and interpreter allocation verify different aspects of conversion?
4. Why compare FP32 and INT8 on identical held-out inputs?
5. What further evidence is required before claiming MCU-compatible latency, flash and RAM usage?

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
- TensorFlow Lite conversion API: https://www.tensorflow.org/api_docs/python/tf/lite/TFLiteConverter
- TensorFlow representative dataset: https://www.tensorflow.org/api_docs/python/tf/lite/RepresentativeDataset
