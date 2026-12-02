# Coin Detection and Recognition

Two classical computer vision exercises for coin images. The detector locates circular boundaries with a custom Hough transform. The classifier uses a custom histogram of oriented gradients (HOG) and a linear SVM to identify the denomination and side of pre-cropped Turkish coins.

![Hough circle detections over a photograph of coins](examples/detected.jpg)

The numbers beside the centers are **Hough votes**. The example photo contains Greek coins and demonstrates detection. The Turkish denomination experiment uses its own labeled data.

## Quick start

Requires Python 3.10+. Run these commands from the repository root in an activated virtual environment.

```bash
python -m pip install -r requirements.txt
python src/coin_pipeline.py detect --image examples/coins.png --output outputs/detected.jpg --min-radius 14 --max-radius 34 --radius-step 1 --threshold 17 --sigma 2.5
```

The supplied photo produces 24 circle candidates with these settings. The radius bounds are in pixels. Smaller steps sample more radii and cost more time. The detector uses grayscale Canny edges, votes for center candidates, keeps local peaks, and suppresses near-duplicate circles across radii. It works best with individually visible, approximately circular boundaries.

### Check the detections against manual labels

![Coin detection with a narrower radius range. Green circles match, amber marks an extra detection, and magenta marks missed coins.](examples/detection-stress.jpg)

| Radius range and vote threshold | Matched | Extra | Missed |
| --- | ---: | ---: | ---: |
| 14–34 px, 17 votes | 24 | 0 | 0 |
| 14–22 px, 15 votes | 18 | 1 | 6 |

This is a single-photo check against [24 approximate manual circles](examples/coins-reference.json). A candidate matches one reference when its center and radius errors are each within 25% of the reference radius. Green circles match, amber marks an extra detection, and magenta marks a missed coin. The [default overlay](examples/detection-evaluation.jpg) and [narrow-radius counts](examples/detection-stress.json) show sensitivity to detector settings on this image.

Add `--report outputs/detections.json` to the detector command to save candidate coordinates and Hough votes. Then run the evaluator.

```bash
python src/evaluate_detection.py --image examples/coins.png --detections outputs/detections.json --reference examples/coins-reference.json --overlay outputs/evaluation.jpg
```

## Classify Turkish coin crops

Arrange already-cropped coins in two directories. The filename prefix supplies the class. Supported denominations are `1kr`, `5kr`, `10kr`, `25kr`, `50kr`, and `1TL`, each with `_obverse` and `_reverse`.

```text
data/
├── train/
│   ├── 1TL_obverse_001.jpg
│   └── 50kr_reverse_001.jpg
└── test/
    ├── 1TL_obverse_020.jpg
    └── 50kr_reverse_020.jpg
```

```bash
python src/coin_pipeline.py classify --train data/train --test data/test --report outputs/classification.json
python -m unittest discover -s tests
```

The classifier resizes each crop to 128 × 128, accumulates unsigned orientation histograms, applies L2-Hys block normalization, and reports test precision, recall, F1, and support. The original training crops are external to the repository. To prepare a replacement dataset, record the source and reuse permission for each photo. Give each physical coin a unique ID and assign the entire ID to one split before creating crops. Keep both sides and all repeated photographs of that coin together.

### Detect and recognize coins in one image

```bash
python src/coin_pipeline.py recognize --image data/turkish-scene.jpg --train data/train --min-radius 14 --max-radius 34 --radius-step 1 --report outputs/recognized.json
```

The `recognize` command trains the SVM on the supplied crops, crops detected circles from the scene, and annotates the predicted denomination and side. The JSON records each circle and class. Adjust the radius range for the camera resolution and distance. For an evaluation, use independent Turkish coin photographs, annotate each circle and class, and count an end-to-end hit only when both the circle and class match. The bundled workflow test uses synthetic crops and a synthetic scene.

## Credits

The detection image is from the Brooklyn Museum collection via [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.coins), which records no known copyright restrictions. See [LICENSE](LICENSE) for the source code.

CI checks installation, dependency compatibility, unit tests and CLI examples on Python 3.12 for each push and pull request. You can also run it from the Actions tab.
