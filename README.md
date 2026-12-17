# Traffic Sign Detection

Road-scene traffic sign detection using YOLOv8n, with training, validation, a held-out test evaluation, ONNX export, and a Streamlit interface.

Developed by Ziad Mahmoud as a computer vision project for the Elevvo Machine Learning internship.

## Results

The saved PyTorch checkpoint was evaluated on 300 held-out GTSDB scenes containing 361 annotated signs.

| Test metric | Result |
| --- | ---: |
| mAP@50 | 68.62% |
| mAP@50–95 | 59.59% |
| Micro precision at confidence 0.50, matching IoU 0.50 | 81.01% |
| Micro recall at confidence 0.50, matching IoU 0.50 | 70.91% |
| Micro F1 at confidence 0.50, matching IoU 0.50 | 75.63% |
| True positives / false positives / false negatives | 256 / 60 / 105 |

Source: [`outputs/test_metrics.json`](outputs/test_metrics.json). The confidence threshold was selected using validation micro F1; the checkpoint and input size were selected using validation mAP@50–95. AP and the fixed-threshold micro metrics measure different aspects of performance. mAP is not classification accuracy.

These are saved **PyTorch** test results. Exporting the checkpoint to ONNX does not establish identical ONNX accuracy or a speed improvement. The app's confidence slider changes predictions, while the saved test metrics remain fixed.

## Dataset and split

The project uses full road scenes from the [German Traffic Sign Detection Benchmark (GTSDB)](https://github.com/houbensebastian/GermanTrafficSignBenchmarks). Download the original dataset from the [official archive](https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html).

| Split | Images | Annotated signs |
| --- | ---: | ---: |
| Training | 480 | 694 |
| Validation | 120 | 157 |
| Test | 300 | 361 |
| Total | 900 | 1,212 |

Development scenes are drawn from image IDs 00000–00599; IDs 00600–00899 are reserved for testing. One exact duplicate annotation row was removed and reported. Images without traffic signs are retained. Exact pixel duplicates are checked before splitting. Bounding boxes are converted from the source's inclusive coordinates to normalized YOLO coordinates.

This experiment predicts **43 detailed sign classes**, rather than the original benchmark's three broad categories. Its scores should therefore not be compared directly with original competition scores. Rare classes, classes absent from validation, and possible near-duplicate scenes limit the interpretation of the results.

The raw dataset and generated YOLO image folders are not included in the repository. Download the source data and follow the dataset-location cell in the training notebook before running preparation or training.

## Training configuration

| Parameter | Value |
| --- | --- |
| Starting checkpoint | YOLOv8n pretrained weights |
| Input size | 960 × 960 |
| Epochs / batch size | 100 / 4 |
| Optimizer | AdamW |
| Initial learning rate / final LR factor | 0.001 / 0.01 |
| Weight decay | 0.0005 |
| Scheduler / warmup | Cosine / 3 epochs |
| Seed | 42 |
| Mixed precision | Disabled; FP32 |
| Horizontal / vertical flips | Disabled |
| Mosaic | 0.4; disabled for the last 10 epochs |
| NMS IoU at inference | 0.70 |

Training hardware: NVIDIA GeForce RTX 4070 Laptop GPU, 8 GB VRAM. Software used for the experiment included Python 3.11, PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, and Ultralytics 8.3.231. Keep the original experiment environment when reproducing the saved results; the requirements files are dependency lists rather than a complete environment lock.

## Input-size experiment

The same trained checkpoint was evaluated at three input sizes. These are **validation** results, not three separately trained models.

| Input size | Validation mAP@50 | Validation mAP@50–95 | Measured predictions/s | Mean latency |
| ---: | ---: | ---: | ---: | ---: |
| 640 | 0.617108 | 0.503280 | 66.77 | 14.98 ms |
| 800 | 0.667242 | 0.567009 | 60.67 | 16.48 ms |
| 960 | 0.697067 | 0.615453 | 49.70 | 20.12 ms |

The selected input size is 960. Timing uses batch-one FP32 predictions on preloaded validation images after warmup, with CUDA synchronization. It includes the prediction pipeline and excludes disk loading, annotation drawing, video encoding, and the Streamlit UI. This single-session benchmark is hardware-dependent and does not measure end-to-end webcam or video FPS. Earlier timings varied; use the matching saved benchmark file when reporting a run.

## Project files

| Path | Purpose |
| --- | --- |
| `traffic_sign_detection.ipynb` | Dataset checks, splitting, training, validation, export, and final test evaluation |
| `app.py` | Streamlit interface |
| `video_processing.py` | Video inference and output encoding |
| `webcam_demo.py` | Local webcam example, if included |
| `requirements.txt` | Notebook and training dependencies |
| `requirements_app.txt` | Interface and inference dependencies |
| `.streamlit/config.toml` | Interface theme and upload settings |
| `models/traffic_signs.pt` | Trained PyTorch checkpoint |
| `models/traffic_signs.onnx` | Exported static-shape ONNX model |
| `outputs/` | Split records, configuration, predictions, metrics, figures, and error analysis |

Keep the filenames used by your submitted notebook and app. If you use `traffic_sign_detection_clean.ipynb` as the final notebook, update the notebook link/name here accordingly and submit the executed version.

## Run the interface

From the project directory, using the Python environment used for the project:

```powershell
python -m pip install -r requirements_app.txt
python -m streamlit run app.py
```

On the development Windows laptop, the explicit command is:

```powershell
& "C:\Program Files\Python311\python.exe" -m streamlit run app.py
```

The interface expects the model files in `models/` and the saved evaluation in `outputs/test_metrics.json`. Select **PyTorch** to use the checkpoint and choose the GPU if CUDA is available. Upload a road image and run detection. Image results can be downloaded along with the detection table. The interface also provides video processing and saved evaluation views.

The ONNX export uses a static 960 × 960 input, batch size 1, FP32, and opset 17. The interface's ONNX path uses ONNX Runtime CPU. An ONNX import error indicates a runtime/environment issue; a successful PyTorch prediction does not verify the ONNX backend. Validate ONNX separately before demonstrating it.

## Reproduce the experiment

1. Install the training dependencies in a compatible Python environment. For CUDA, use the appropriate official PyTorch build for the machine.
2. Download GTSDB, extract the full scenes and `gt.txt`, and set the dataset location in the notebook.
3. Run the notebook in order: inspect the annotations, prepare splits, train, compare validation results, select the confidence threshold, and export the model.
4. Use the notebook's explicit final-test switch only after model selection. Preserve the final test report and matching checkpoint.
5. Copy the selected checkpoint to `models/traffic_signs.pt` and the ONNX export to `models/traffic_signs.onnx`, preserving the originals.

The SHA-256 of the checkpoint associated with the saved test report is:

```text
2e900bc5725cbf9bb82448bbe1a68d89ad1734a33bc5a6e6ecc44d3822cc8d83
```

## References

- [GTSDB source and documentation](https://github.com/houbensebastian/GermanTrafficSignBenchmarks)
- [Original dataset archive](https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html)
- [Ultralytics](https://github.com/ultralytics/ultralytics)

Dataset and third-party software remain subject to their respective terms and licenses.
