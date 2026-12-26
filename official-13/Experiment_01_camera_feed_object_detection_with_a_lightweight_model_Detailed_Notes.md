# Experiment 01 — Camera-feed object detection with a lightweight model

**Course:** Embedded AI and Edge Computing (24CS02HF) · CO5  
**Mode:** Google Colab CPU, entirely software-based simulation · No board, camera, sensor, actuator or instrumentation required.

## 1. Official aim
Detect objects from a camera feed using a lightweight AI model suitable for embedded devices such as Raspberry Pi.

## 2. What students will learn
Inspect tensor shapes, pixel intensity ranges, model depth, feature extraction and batch inference. Compare true versus predicted tile labels and explain errors around mixed tiles or background.

## 3. Background theory: Computer vision at the edge
Object detection answers both what and where. A synthetic 64 × 64 RGB camera frame has four 32 × 32 tiles; a small decision tree classifies each tile by mean RGB. A non-background prediction is a bounding box. This simplified detector assumes aligned colored tiles, not general-purpose or physical camera vision. RGB means are features; tile accuracy = correct classifications / total tiles.

A frame is an H×W×3 tensor. Channel means reduce each tile to three numerical features. A shallow tree makes a bounded number of comparisons per tile; unlike a CNN-based detector, this representation cannot locate an object within a tile or separate two different objects in one tile. Grid classification is a deliberately simplified detector.

**Mathematical interpretation and worked example:** A 64×64 RGB image with four 32×32 tiles yields four feature vectors of length three. A true object that covers a fraction of a tile changes the RGB average; two colors can produce similar averages. Precision = TP/(TP+FP), recall = TP/(TP+FN), and accuracy = correct labels / all labels. IoU is intersection area divided by union area.

**Operational flow:**  
```text
Virtual frame → tiles → mean RGB features → decision tree → labeled boxes → class-wise evaluation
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
1. An RGB frame is 64 × 64 with 32 × 32 tiles. Derive the number of feature vectors per frame and their dimensions. How do these change if tiles are 16 × 16?
2. A tile contains equal areas of red [220,30,30] and green [30,220,30]. Calculate its mean RGB. Explain why this feature may confuse the tile classifier.
3. Explain how depth-limited decision trees reduce inference cost. Derive the maximum number of comparisons for one prediction at depth 3.
4. For a tile with coordinates (row=1, column=0), compute the bounding box in pixel coordinates. Explain why this approximation fails for an object spanning tiles.
5. Design an evaluation protocol with precision, recall and tile accuracy. Explain why accuracy alone may be misleading when background tiles dominate.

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
output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_01_outputs'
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
11. `output_dir=(Path('/content') if Path('/content').is_dir() else Path.cwd()) / 'embedded_ai_exp_01_outputs'` — Choose a private local runtime output directory; do not mount or write to Drive.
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
from matplotlib.patches import Rectangle
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(7)
colors = np.array([[20,20,20],[220,30,30],[30,220,30]])
names = ['background','red','green']
y = np.repeat(np.arange(3), 60)
X = colors[y] + rng.normal(0, 15, (180,3))
model = DecisionTreeClassifier(max_depth=3, random_state=7)
model.fit(X, y)
```


### Line-by-line explanation

1. `import numpy as np` — Import NumPy for pixel arrays and random values.
2. `import matplotlib.pyplot as plt` — Import Matplotlib for visualizing camera frames.
3. `from matplotlib.patches import Rectangle` — Rectangle draws a detected tile boundary.
4. `from sklearn.tree import DecisionTreeClassifier` — A shallow tree is a lightweight classifier.
5. `rng = np.random.default_rng(7)` — Fix the seed for repeatable synthetic examples.
6. `colors = np.array([[20,20,20],[220,30,30],[30,220,30]])` — Define background, red object and green object RGB prototypes.
7. `names = ['background','red','green']` — Map numeric class IDs to human-readable labels.
8. `y = np.repeat(np.arange(3), 60)` — Create 60 training samples for each class.
9. `X = colors[y] + rng.normal(0, 15, (180,3))` — Add noise to the three training features per sample.
10. `model = DecisionTreeClassifier(max_depth=3, random_state=7)` — Limit tree depth to three levels.
11. `model.fit(X, y)` — Learn color classification from labelled feature vectors.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 3 — Baseline implementation — step 2

Run this baseline block in order. It starts with `correct = total = 0` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
correct = total = 0
```


### Line-by-line explanation

1. `correct = total = 0` — Initialize counters to evaluate all camera tiles.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 4 — Baseline implementation — step 3

Run this baseline block in order. It starts with `for frame_id in range(3):` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
for frame_id in range(3):
    truth = rng.integers(0, 3, size=(2,2))
    frame = np.repeat(np.repeat(colors[truth],32,0),32,1)
    frame = np.clip(frame+rng.normal(0,10,frame.shape),0,255).astype('uint8')
    fig, ax = plt.subplots(figsize=(4,4))
    ax.imshow(frame)
    for r,c in np.ndindex(2,2):
        tile = frame[r*32:(r+1)*32,c*32:(c+1)*32]
        pred = int(model.predict([tile.mean(axis=(0,1))])[0])
        correct += int(pred == truth[r,c]); total += 1
        if pred != 0:
            ax.add_patch(Rectangle((c*32,r*32),32,32,fill=False,ec='yellow',lw=2))
            ax.text(c*32,r*32+8,names[pred],color='white')
        print(frame_id,r,c,names[truth[r,c]],names[pred])
    ax.set_title(f'Virtual frame {frame_id}'); plt.show()
```


### Line-by-line explanation

1. `for frame_id in range(3):` — Produce and analyze three independent virtual frames.
2. `    truth = rng.integers(0, 3, size=(2,2))` — Choose one true class per tile.
3. `    frame = np.repeat(np.repeat(colors[truth],32,0),32,1)` — Expand the 2×2 class matrix into a 64×64 RGB image.
4. `    frame = np.clip(frame+rng.normal(0,10,frame.shape),0,255).astype('uint8')` — Simulate noisy pixels within the valid 8-bit range.
5. `    fig, ax = plt.subplots(figsize=(4,4))` — Create a plotting surface for one virtual frame.
6. `    ax.imshow(frame)` — Display the resulting camera image.
7. `    for r,c in np.ndindex(2,2):` — Visit every tile using its row and column.
8. `        tile = frame[r*32:(r+1)*32,c*32:(c+1)*32]` — Crop the tile using row and column offsets.
9. `        pred = int(model.predict([tile.mean(axis=(0,1))])[0])` — Average pixels by channel and classify the resulting RGB vector.
10. `        correct += int(pred == truth[r,c]); total += 1` — Count whether the tile classification matches known ground truth.
11. `        if pred != 0:` — Background tiles are not drawn as detected objects.
12. `            ax.add_patch(Rectangle((c*32,r*32),32,32,fill=False,ec='yellow',lw=2))` — Outline the tile at its image coordinates.
13. `            ax.text(c*32,r*32+8,names[pred],color='white')` — Annotate the detection with its class name.
14. `        print(frame_id,r,c,names[truth[r,c]],names[pred])` — Print frame, tile coordinates, true class and prediction.
15. `    ax.set_title(f'Virtual frame {frame_id}'); plt.show()` — Display the annotated image for visual inspection.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 5 — Baseline implementation — step 4

Run this baseline block in order. It starts with `print('Tile accuracy:',correct/total)` and builds upon preceding variables. Read the line-by-line explanation, then inspect the cell output.


```python
print('Tile accuracy:',correct/total)
```


### Line-by-line explanation

1. `print('Tile accuracy:',correct/total)` — Compute the proportion of correct tile labels across all frames.

**What to observe:** Observe the actual printed intermediate values, if any. Variables and trained models are retained for subsequent cells.

## Code cell 6 — Generate a repeatable stream of synthetic camera frames

The original four-tile demonstration explains the idea. Scale it to a longer stream, preserving a ground truth grid per frame. Each class still assumes a solid RGB color; this is deliberately not a general detector.


```python
def build_frame(frame_id, noise_std=18, tile_size=32):
    local_rng = np.random.default_rng(1000 + frame_id)
    labels = local_rng.integers(0, 3, size=(2, 2))
    ideal = np.repeat(np.repeat(colors[labels], tile_size, axis=0), tile_size, axis=1)
    noise = local_rng.normal(0, noise_std, size=ideal.shape)
    noisy = np.clip(ideal + noise, 0, 255).astype(np.uint8)
    return noisy, labels
def extract_tiles(image, tile_size=32):
    features, boxes = [], []
    for row, col in np.ndindex(2, 2):
        y0, x0 = row * tile_size, col * tile_size
        patch = image[y0:y0+tile_size, x0:x0+tile_size]
        features.append(patch.mean(axis=(0, 1)))
        boxes.append((x0, y0, tile_size, tile_size))
    return np.asarray(features), boxes
sample_image, sample_truth = build_frame(0)
sample_features, sample_boxes = extract_tiles(sample_image)
print('Input frame shape:', sample_image.shape)
print('Feature matrix shape:', sample_features.shape)
print(pd.DataFrame(sample_features, columns=['mean_R','mean_G','mean_B']).round(2))
assert sample_features.shape == (4, 3)
```


### Line-by-line explanation

1. `def build_frame(frame_id, noise_std=18, tile_size=32):` — Define a reusable generator with independent frame seed and adjustable noise.
2. `    local_rng = np.random.default_rng(1000 + frame_id)` — Fix each frame's random generator so changing noise does not change its class layout.
3. `    labels = local_rng.integers(0, 3, size=(2, 2))` — Assign one ground-truth class to every grid cell.
4. `    ideal = np.repeat(np.repeat(colors[labels], tile_size, axis=0), tile_size, axis=1)` — Expand grid colors into a complete RGB pixel image.
5. `    noise = local_rng.normal(0, noise_std, size=ideal.shape)` — Generate zero-mean Gaussian perturbations in each pixel channel.
6. `    noisy = np.clip(ideal + noise, 0, 255).astype(np.uint8)` — Clip values to the legal 8-bit range before converting to integer pixels.
7. `    return noisy, labels` — Return both the emulated camera image and the reference labels.
8. `def extract_tiles(image, tile_size=32):` — Define feature extraction independently of classification.
9. `    features, boxes = [], []` — Start lists for mean RGB features and bounding coordinates.
10. `    for row, col in np.ndindex(2, 2):` — Visit the four tiles in consistent row-major order.
11. `        y0, x0 = row * tile_size, col * tile_size` — Compute pixel coordinates of the top-left corner.
12. `        patch = image[y0:y0+tile_size, x0:x0+tile_size]` — Crop the image to the selected tile.
13. `        features.append(patch.mean(axis=(0, 1)))` — Average rows and columns, retaining one value per color channel.
14. `        boxes.append((x0, y0, tile_size, tile_size))` — Save rectangle position and dimensions for visualization.
15. `    return np.asarray(features), boxes` — Return an array of four feature vectors and their locations.
16. `sample_image, sample_truth = build_frame(0)` — Generate a known reproducible test frame.
17. `sample_features, sample_boxes = extract_tiles(sample_image)` — Extract features and pixel coordinates.
18. `print('Input frame shape:', sample_image.shape)` — Check that the frame has height, width and three channels.
19. `print('Feature matrix shape:', sample_features.shape)` — Check four rows and three RGB features.
20. `print(pd.DataFrame(sample_features, columns=['mean_R','mean_G','mean_B']).round(2))` — Examine features before classification.
21. `assert sample_features.shape == (4, 3)` — Fail early if the feature extractor has a dimension error.

**What to observe:** Expect a 64×64×3 image and a 4×3 feature matrix. Explain why this representation loses texture and shape.

## Code cell 7 — Run streaming inference, evaluate and visualize

Record predictions per tile rather than only a single accuracy number. Separate feature extraction and inference clocks; times reflect the host, not Raspberry Pi.


```python
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
records = []
for frame_id in range(30):
    image, truth_grid = build_frame(frame_id)
    tick = time.perf_counter_ns()
    tile_features, boxes = extract_tiles(image)
    feature_ms = (time.perf_counter_ns() - tick) / 1e6
    tick = time.perf_counter_ns()
    predictions = model.predict(tile_features)
    inference_ms = (time.perf_counter_ns() - tick) / 1e6
    for index, (actual, pred) in enumerate(zip(truth_grid.ravel(), predictions)):
        x0, y0, width, height = boxes[index]
        records.append({'frame':frame_id,'tile':index,'actual':names[actual],'prediction':names[pred], 'x':x0,'y':y0,'width':width,'height':height,'feature_batch_ms':feature_ms,'inference_batch_ms':inference_ms})
results = pd.DataFrame(records)
results['correct'] = results.actual == results.prediction
print(results.head(8).to_string(index=False))
print('Tile accuracy:', results.correct.mean())
print(classification_report(results.actual, results.prediction, labels=names, zero_division=0))
cm = confusion_matrix(results.actual, results.prediction, labels=names)
ConfusionMatrixDisplay(cm, display_labels=names).plot(cmap='Blues')
plt.title('Synthetic tile-classification confusion matrix')
plt.show()
frame_times = results.drop_duplicates('frame')
print(frame_times[['feature_batch_ms','inference_batch_ms']].describe().round(4))
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
for ax, mode in zip(axes, ['actual','prediction']):
    ax.imshow(sample_image)
    for rec in results[results.frame==0].itertuples(index=False):
        label = getattr(rec, mode)
        if label != 'background':
            ax.add_patch(Rectangle((rec.x,rec.y),rec.width,rec.height,fill=False,ec='yellow',lw=2))
            ax.text(rec.x,rec.y+8,label,color='white',fontsize=9)
    ax.set_title(mode.capitalize())
    ax.axis('off')
plt.tight_layout(); plt.show()
```


### Line-by-line explanation

1. `from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay` — Import class-wise metrics and confusion visualization.
2. `records = []` — Prepare a list of per-tile experimental records.
3. `for frame_id in range(30):` — Process 30 independent virtual camera frames.
4. `    image, truth_grid = build_frame(frame_id)` — Generate a noisy frame and reference labels.
5. `    tick = time.perf_counter_ns()` — Start the host feature-extraction timer.
6. `    tile_features, boxes = extract_tiles(image)` — Extract compact RGB features for all four tiles.
7. `    feature_ms = (time.perf_counter_ns() - tick) / 1e6` — Convert nanoseconds to milliseconds.
8. `    tick = time.perf_counter_ns()` — Start a separate inference timer.
9. `    predictions = model.predict(tile_features)` — Predict all four tile classes as one batch.
10. `    inference_ms = (time.perf_counter_ns() - tick) / 1e6` — Measure the batch prediction duration only.
11. `    for index, (actual, pred) in enumerate(zip(truth_grid.ravel(), predictions)):` — Pair expected and predicted labels for each tile.
12. `        x0, y0, width, height = boxes[index]` — Retrieve the tile's bounding rectangle.
13. `        records.append({'frame':frame_id,'tile':index,'actual':names[actual],'prediction':names[pred], 'x':x0,'y':y0,'width':width,'height':height,'feature_batch_ms':feature_ms,'inference_batch_ms':inference_ms})` — Store geometry, class labels and host batch timing in one row.
14. `results = pd.DataFrame(records)` — Construct a labeled observation table.
15. `results['correct'] = results.actual == results.prediction` — Compute a Boolean correctness flag per tile.
16. `print(results.head(8).to_string(index=False))` — Inspect the first two frames' individual detections.
17. `print('Tile accuracy:', results.correct.mean())` — Divide correct tiles by all evaluated tiles.
18. `print(classification_report(results.actual, results.prediction, labels=names, zero_division=0))` — Report precision, recall and F1 for each class including background.
19. `cm = confusion_matrix(results.actual, results.prediction, labels=names)` — Count real versus predicted tile classes.
20. `ConfusionMatrixDisplay(cm, display_labels=names).plot(cmap='Blues')` — Show which classes are confused.
21. `plt.title('Synthetic tile-classification confusion matrix')` — Label the figure as synthetic.
22. `plt.show()` — Display the matrix.
23. `frame_times = results.drop_duplicates('frame')` — Retain one timing record per frame rather than four repeated tile timings.
24. `print(frame_times[['feature_batch_ms','inference_batch_ms']].describe().round(4))` — Summarize host batch latency without implying hardware deployment.
25. `fig, axes = plt.subplots(1, 2, figsize=(9, 4))` — Allocate side-by-side plots for true and predicted detections.
26. `for ax, mode in zip(axes, ['actual','prediction']):` — Compare the reference and model outputs for frame 0.
27. `    ax.imshow(sample_image)` — Display the same underlying virtual frame.
28. `    for rec in results[results.frame==0].itertuples(index=False):` — Loop over the four saved records for the selected frame.
29. `        label = getattr(rec, mode)` — Obtain the reference or prediction depending on the subplot.
30. `        if label != 'background':` — Skip rectangles for empty tiles.
31. `            ax.add_patch(Rectangle((rec.x,rec.y),rec.width,rec.height,fill=False,ec='yellow',lw=2))` — Draw the tile-aligned bounding box.
32. `            ax.text(rec.x,rec.y+8,label,color='white',fontsize=9)` — Add the class name inside the box.
33. `    ax.set_title(mode.capitalize())` — Indicate whether boxes are reference labels or predictions.
34. `    ax.axis('off')` — Remove irrelevant plot axes.
35. `plt.tight_layout(); plt.show()` — Show both views for qualitative verification.

**What to observe:** The longer stream contains 120 evaluated tiles. Review precision and recall alongside accuracy. Timing is explicitly batch timing, duplicated per tile only for recordkeeping.

## Code cell 8 — Export observations and reproducibility record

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

The complete program executed sequentially in the local host Python environment and produced 120 observation rows. This is illustrative verified software output, not physical hardware or an actual student Colab run. Your numerical timings may vary.

**Preview of observations.csv**

| frame | tile | actual | prediction | x | y | width | height |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | background | background | 0 | 0 | 32 | 32 |
| 0 | 1 | red | red | 32 | 0 | 32 | 32 |
| 0 | 2 | green | green | 0 | 32 | 32 | 32 |
| 0 | 3 | red | red | 32 | 32 | 32 | 32 |
| 1 | 0 | green | green | 0 | 0 | 32 | 32 |

Use this example to understand column meanings, not as a substitute for your own run.

## Observation record (complete with actual values)
| Frame | Tile (row,col) | True class | Predicted class | Correct? |
| --- | --- | --- | --- | --- |
| 0 | 0,0 |  |  |  |
| 0 | 0,1 |  |  |  |
| 0 | 1,0 |  |  |  |
| 1 | 0,0 |  |  |  |
| 2 | 1,1 |  |  |  |

Inspect the extended observation CSV file and record the relevant values in the student workbook. Use actual run data; benchmark and simulation outputs may differ across environments.

## Analysis and inferences
1. Calculate overall tile accuracy from the printed counts.
2. Explain at least one condition that could cause a missed or wrongly located object.
3. State why simulated tile detection is not proof of Raspberry Pi deployment.

**Interpretation checklist**
- State which input, threshold, feature, model or metric was changed.
- Use actual output values with correct units. Distinguish model quality from computed estimates and wall-clock measurements.
- Explain at least one limit of the abstraction; compare the baseline and extended activity, and avoid extrapolating to hardware without evidence.
- Write a conclusion based on the results you observed, not a predetermined outcome.

## Advanced post-lab questions (complete independently)
1. Modify the simulator to vary Gaussian noise (standard deviations 10, 30 and 60) and tree depth (2, 3 and 5). Use fixed ground truth and seeds; record tile accuracy, class-wise precision/recall and model size. Recommend a compact configuration with justification.
2. Introduce a mixed-color tile and one additional color class. Update training labels and bounding-box generation, calculate IoU for a partly covered tile with a known object box, and report failure cases of the tile detector.

## Advanced viva voce
1. Why does averaging along axes (0,1) preserve three features but discard spatial layout?
2. If accuracy is high but recall for red objects is low, how would you diagnose the class imbalance?
3. How does halving tile width affect inference count and possible localization precision?
4. Why must the training and evaluation noise distributions be documented?
5. What additional steps would be needed to establish accuracy and latency on an actual camera-enabled edge device?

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
- DecisionTreeClassifier: https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
