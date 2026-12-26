# Experiment 01 — Camera-feed object detection with a lightweight model

**Course:** 24CS02HF · Embedded AI and Edge Computing · CO5  
**Mode:** Google Colab, simulation only; no physical sensors, boards or robots.

## Aim (official practical)
Detect objects from a camera feed using a lightweight AI model suitable for embedded devices such as Raspberry Pi.

## Theory and simulation assumptions
Object detection answers both what and where. A synthetic 64 × 64 RGB camera frame has four 32 × 32 tiles; a small decision tree classifies each tile by mean RGB. A non-background prediction is a bounding box. This simplified detector assumes aligned colored tiles, not general-purpose or physical camera vision. RGB means are features; tile accuracy = correct classifications / total tiles.

## Before you begin
- Open [Google Colab](https://colab.research.google.com/). Upload the matching notebook using File → Upload notebook, or use Open in Colab from the repository.
- Select a Python 3 CPU runtime. Connect. Use the notebook in the listed order. Run the program cell with Shift+Enter; no external datasets or Drive mount required.
- If a needed module is missing, run `%pip install numpy matplotlib scikit-learn` in a separate cell; Experiment 04 needs a TensorFlow runtime with Keras 3 export and TensorFlow Lite APIs. If TensorFlow is not installed, install a compatible TensorFlow package for the selected Python runtime, restart the runtime, and rerun. Do not report quantization as complete if conversion fails.
- Read the program before running; record actual output and keep the notebook. Do not substitute fabricated metrics. Runtime timing differs across hosts.

## Pre-lab
1. What is the difference between image classification and object detection?
2. What is a bounding box and how is it represented?
3. Why use a lightweight model at the edge?
4. How does an RGB mean feature summarize a tile?
5. What assumptions restrict this detector?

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
from matplotlib.patches import Rectangle
from sklearn.tree import DecisionTreeClassifier
rng = np.random.default_rng(7)
colors = np.array([[20,20,20],[220,30,30],[30,220,30]])
names = ['background','red','green']
y = np.repeat(np.arange(3), 60)
X = colors[y] + rng.normal(0, 15, (180,3))
model = DecisionTreeClassifier(max_depth=3, random_state=7)
model.fit(X, y)
correct = total = 0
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
print('Tile accuracy:',correct/total)
```

## Line-by-line explanation

| Line | Code | Explanation |
|---:|---|---|
| 1 | `import numpy as np` | Import NumPy for pixel arrays and random values. |
| 2 | `import matplotlib.pyplot as plt` | Import Matplotlib for visualizing camera frames. |
| 3 | `from matplotlib.patches import Rectangle` | Rectangle draws a detected tile boundary. |
| 4 | `from sklearn.tree import DecisionTreeClassifier` | A shallow tree is a lightweight classifier. |
| 5 | `rng = np.random.default_rng(7)` | Fix the seed for repeatable synthetic examples. |
| 6 | `colors = np.array([[20,20,20],[220,30,30],[30,220,30]])` | Define background, red object and green object RGB prototypes. |
| 7 | `names = ['background','red','green']` | Map numeric class IDs to human-readable labels. |
| 8 | `y = np.repeat(np.arange(3), 60)` | Create 60 training samples for each class. |
| 9 | `X = colors[y] + rng.normal(0, 15, (180,3))` | Add noise to the three training features per sample. |
| 10 | `model = DecisionTreeClassifier(max_depth=3, random_state=7)` | Limit tree depth to three levels. |
| 11 | `model.fit(X, y)` | Learn color classification from labelled feature vectors. |
| 12 | `correct = total = 0` | Initialize counters to evaluate all camera tiles. |
| 13 | `for frame_id in range(3):` | Produce and analyze three independent virtual frames. |
| 14 | `    truth = rng.integers(0, 3, size=(2,2))` | Choose one true class per tile. |
| 15 | `    frame = np.repeat(np.repeat(colors[truth],32,0),32,1)` | Expand the 2×2 class matrix into a 64×64 RGB image. |
| 16 | `    frame = np.clip(frame+rng.normal(0,10,frame.shape),0,255).astype('uint8')` | Simulate noisy pixels within the valid 8-bit range. |
| 17 | `    fig, ax = plt.subplots(figsize=(4,4))` | Create a plotting surface for one virtual frame. |
| 18 | `    ax.imshow(frame)` | Display the resulting camera image. |
| 19 | `    for r,c in np.ndindex(2,2):` | Visit every tile using its row and column. |
| 20 | `        tile = frame[r*32:(r+1)*32,c*32:(c+1)*32]` | Crop the tile using row and column offsets. |
| 21 | `        pred = int(model.predict([tile.mean(axis=(0,1))])[0])` | Average pixels by channel and classify the resulting RGB vector. |
| 22 | `        correct += int(pred == truth[r,c]); total += 1` | Count whether the tile classification matches known ground truth. |
| 23 | `        if pred != 0:` | Background tiles are not drawn as detected objects. |
| 24 | `            ax.add_patch(Rectangle((c*32,r*32),32,32,fill=False,ec='yellow',lw=2))` | Outline the tile at its image coordinates. |
| 25 | `            ax.text(c*32,r*32+8,names[pred],color='white')` | Annotate the detection with its class name. |
| 26 | `        print(frame_id,r,c,names[truth[r,c]],names[pred])` | Print frame, tile coordinates, true class and prediction. |
| 27 | `    ax.set_title(f'Virtual frame {frame_id}'); plt.show()` | Display the annotated image for visual inspection. |
| 28 | `print('Tile accuracy:',correct/total)` | Compute the proportion of correct tile labels across all frames. |

## Observation record

| Frame | Tile (row,col) | True class | Predicted class | Correct? |
| --- | --- | --- | --- | --- |
| 0 | 0,0 |  |  |  |
| 0 | 0,1 |  |  |  |
| 0 | 1,0 |  |  |  |
| 1 | 0,0 |  |  |  |
| 2 | 1,1 |  |  |  |

## Interpretation and analysis
1. Calculate overall tile accuracy from the printed counts.
2. Explain at least one condition that could cause a missed or wrongly located object.
3. State why simulated tile detection is not proof of Raspberry Pi deployment.

## Post-lab activities
1. Change the noise standard deviation from 10 to 60 and compare tile accuracy and two visible detections.
2. Create an additional color class; update the training data, class mapping, and detector; explain how it handles the new class.

## Viva practice
1. What is inference?
2. Why use max_depth?
3. What does axis=(0,1) do?
4. What is the role of ground truth?
5. How could a real camera detector differ?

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