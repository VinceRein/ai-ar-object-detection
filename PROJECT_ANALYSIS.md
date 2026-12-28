# yolo_flutter Project Analysis & Upgrade Guide

## Overview
**Project Name**: yolo_flutter (v0.5.0+5)  
**Type**: Flutter cross-platform app (Android/Linux tested) for **on-device YOLO object detection** using TensorFlow Lite.  
**Repo**: https://github.com/ferraridamiano/yolo_flutter (inferred from MainActivity.kt).  
**Demo**: Pick gallery image → Detect 80 COCO objects → Overlay bboxes with labels/confidences.

![Sample](images/image_1.jpg) ![Sample](images/image_2.jpg)

## How It Works (Step-by-Step)
1. **main.dart**: `MaterialApp(home: HomePage())`.
2. **home_page.dart**:
   - `ImagePicker` gallery select.
   - Sliders: Confidence (0.4), IoU (0.1), Agnostic NMS toggle.
   - `cv.imread(path)` → `YoloModel.infer()` → `postprocess()` → `Bbox` overlays.
3. **yolo.dart (YoloModel)**:
   - Load: `Interpreter.fromAsset('assets/models/yolov11n.tflite')` (640x640x3 input).
   - Infer: OpenCV resize → RGB → Float32List [0,1] → Run → Raw output `[8400 x 84]` (bbox+classes).
   - Postprocess: `nms()` → Scale bboxes.
4. **Other**:
   - `nms.dart`: Custom Dart NMS.
   - `bbox.dart`: Bounding box widgets.
   - `labels.dart`: 80 COCO labels w/ colors (Person=FF69B4, etc.).

**Output**: Image w/ colored bboxes, live threshold tuning, debug logs (infer/NMS ms).

## Tech Stack & Dependencies (pubspec.yaml)
```
environment:
  sdk: '>=3.0.6 <4.0.0'
  flutter: '>=3.29.0 <4.0.0'

dependencies:
  tflite_flutter: ^0.12.1     # TFLite interpreter
  image_picker: ^1.2.1        # Gallery picker
  dartcv4: ^2.1.0+1           # OpenCV (imgproc/codecs only)

flutter:
  assets:
    - assets/models/yolov8n.tflite  # Note: code uses yolov11n.tflite
```
- **Models**: yolov8n.tflite (assets), yolov8n.onnx/pt, saved_model, calibration .npy.
- **Platforms**: Android/app, Linux (w/ libtensorflowlite_c), build/ configs.
- **No**: Camera, GPU, iOS full test.

## Issues/Limitations
- **Outdated deps**: tflite_flutter 0.12.1 (latest 0.15.x: better delegates, isolation).
- **Model mismatch**: pubspec yolov8n vs code yolov11n.
- **Gallery only**: No live camera/video.
- **CPU-only**: No NNAPI/CoreML/GPU (~2-5x slower).
- **Linux custom**: blobs/libtensorflowlite_c-linux.so.

## Upgrade Plan
### Phase 1: Quick Fixes (5 min)
1. Update pubspec.yaml deps to latest.
2. Add yolov11n.tflite to assets.
3. `flutter pub get`.

### Phase 2: Features (30 min)
1. **Add Camera**: `camera: ^0.11.0`, CameraPreview + frame capture → infer loop.
2. **Delegates**: TFLite GPU/NNAPI (Android speedup).
3. **YOLOv12**: Export latest model.
4. **UI**: FPS counter, save detections, video mode.

### Phase 3: Polish
- Web/Windows support.
- Custom models/labels loader.
- Quantized INT8 for mobile.

**Run Current**: `flutter run` (Android emulator/device).  
**To Upgrade**: Reply \"proceed phase 1\".


bbox.dart
import 'package:flutter/material.dart';

class Bbox extends StatelessWidget {
  final double x;
  final double y;
  final double width;
  final double height;
  final String label;
  final double score;
  final Color color;

  const Bbox(
    this.x,
    this.y,
    this.width,
    this.height,
    this.label,
    this.score,
    this.color, {
    super.key,
  });

  @override
  Widget build(BuildContext context) {
    return Positioned(
      top: y - height / 2,
      left: x - width / 2,
      width: width,
      height: height,
      child: Container(
        decoration: BoxDecoration(
          border: Border.all(color: color, width: 3),
          borderRadius: const BorderRadius.all(Radius.circular(4)),
        ),
        child: Align(
          alignment: Alignment.topLeft,
          child: FittedBox(
            child: Container(
              color: color,
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: <Widget>[
                  Text(label),
                  Text(' ${(score * 100).toStringAsFixed(0)}%'),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

home_page.dart
import 'dart:io';
import 'dart:math';
import 'package:dartcv4/dartcv.dart' as cv;
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:yolo_flutter/bbox.dart';
import 'package:yolo_flutter/labels.dart';
import 'package:yolo_flutter/yolo.dart';

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  static const inModelWidth = 640;
  static const inModelHeight = 640;
  static const numClasses = 80;

  static const double maxImageWidgetHeight = 400;

  final YoloModel model = YoloModel(
    'assets/models/yolov11n.tflite',
    inModelWidth,
    inModelHeight,
    numClasses,
  );
  File? imageFile;

  double confidenceThreshold = 0.4;
  double iouThreshold = 0.1;
  bool agnosticNMS = false;

  List<List<double>>? inferenceOutput;
  List<int> classes = [];
  List<List<double>> bboxes = [];
  List<double> scores = [];

  int? imageWidth;
  int? imageHeight;

  @override
  void initState() {
    super.initState();
    model.init();
  }

  @override
  Widget build(BuildContext context) {
    final ImagePicker picker = ImagePicker();

    final double displayWidth = MediaQuery.of(context).size.width;

    const textPadding = EdgeInsets.symmetric(horizontal: 16);

    double resizeFactor = 1;

    if (imageWidth != null && imageHeight != null) {
      double k1 = displayWidth / imageWidth!;
      double k2 = maxImageWidgetHeight / imageHeight!;
      resizeFactor = min(k1, k2);
    }

    List<Bbox> bboxesWidgets = [];
    for (int i = 0; i < bboxes.length; i++) {
      final box = bboxes[i];
      final boxClass = classes[i];
      final label = labels[boxClass];
      bboxesWidgets.add(
        Bbox(
          box[0] * resizeFactor,
          box[1] * resizeFactor,
          box[2] * resizeFactor,
          box[3] * resizeFactor,
          label.$1,
          scores[i],
          label.$2,
        ),
      );
    }

    return Scaffold(
      appBar: AppBar(title: const Text('YOLO')),
      body: ListView(
        children: [
          InkWell(
            onTap: () async {
              final XFile? newImageFile =
                  await picker.pickImage(source: ImageSource.gallery);
              if (newImageFile != null) {
                setState(() {
                  imageFile = File(newImageFile.path);
                });
                final image = cv.imread(newImageFile.path);
                imageWidth = image.cols;
                imageHeight = image.rows;
                inferenceOutput = model.infer(image);
                image.dispose();
                updatePostprocess();
              }
            },
            child: SizedBox(
              height: maxImageWidgetHeight,
              child: Center(
                child: Stack(
                  children: [
                    if (imageFile == null)
                      Column(
                        mainAxisAlignment: MainAxisAlignment.center,
                        children: [
                          const Icon(
                            Icons.file_open_outlined,
                            size: 80,
                          ),
                          Text(
                            'Pick an image',
                            style: Theme.of(context).textTheme.headlineMedium,
                          ),
                        ],
                      )
                    else
                      Image.file(imageFile!),
                    ...bboxesWidgets,
                  ],
                ),
              ),
            ),
          ),
          const SizedBox(height: 30),
          Padding(
            padding: textPadding,
            child: Row(
              children: [
                Text(
                  'Confidence threshold:',
                  style: Theme.of(context).textTheme.bodyLarge,
                ),
                const SizedBox(width: 8),
                Text(
                  '${(confidenceThreshold * 100).toStringAsFixed(0)}%',
                  style: Theme.of(context)
                      .textTheme
                      .bodyLarge
                      ?.copyWith(fontWeight: FontWeight.bold),
                ),
              ],
            ),
          ),
          const Padding(
            padding: textPadding,
            child: Text(
              'If high, only the clearly recognizable objects will be detected. If low even not clear objects will be detected.',
            ),
          ),
          Slider(
            value: confidenceThreshold,
            min: 0,
            max: 1,
            divisions: 100,
            onChanged: (value) {
              setState(() {
                confidenceThreshold = value;
                updatePostprocess();
              });
            },
          ),
          const SizedBox(height: 8),
          Padding(
            padding: textPadding,
            child: Row(
              children: [
                Text(
                  'IoU threshold',
                  style: Theme.of(context).textTheme.bodyLarge,
                ),
                const SizedBox(width: 8),
                Text(
                  '${(iouThreshold * 100).toStringAsFixed(0)}%',
                  style: Theme.of(context)
                      .textTheme
                      .bodyLarge
                      ?.copyWith(fontWeight: FontWeight.bold),
                ),
              ],
            ),
          ),
          const Padding(
            padding: textPadding,
            child: Text(
              'If high, overlapped objects will be detected. If low, only separated objects will be correctly detected.',
            ),
          ),
          Slider(
            value: iouThreshold,
            min: 0,
            max: 1,
            divisions: 100,
            onChanged: (value) {
              setState(() {
                iouThreshold = value;
                updatePostprocess();
              });
            },
          ),
          SwitchListTile(
            value: agnosticNMS,
            title: Text(
              'Agnostic NMS',
              style: Theme.of(context).textTheme.bodyLarge,
            ),
            subtitle: Text(
              agnosticNMS
                  ? 'Treat all the detections as the same object'
                  : 'Detections with different labels are different objects',
            ),
            onChanged: (value) {
              setState(() {
                agnosticNMS = value;
                updatePostprocess();
              });
            },
          ),
        ],
      ),
    );
  }

  void updatePostprocess() {
    if (inferenceOutput == null) {
      return;
    }
    final (newClasses, newBboxes, newScores) = model.postprocess(
      inferenceOutput!,
      imageWidth!,
      imageHeight!,
      confidenceThreshold: confidenceThreshold,
      iouThreshold: iouThreshold,
      agnostic: agnosticNMS,
    );
    debugPrint('Detected ${newBboxes.length} bboxes');
    setState(() {
      classes = newClasses;
      bboxes = newBboxes;
      scores = newScores;
    });
  }
}

labels.dart

import 'package:flutter/material.dart';

const labels = [
  ('Person', Color(0XFFFFC0CB)),
  ('Bicycle', Color(0XFFFF69B4)),
  ('Car', Color(0XFF7FFFD4)),
  ('Motorbike', Color(0XFF87CEFA)),
  ('Airplane', Color(0XFFEE82EE)),
  ('Bus', Color(0XFFF5DEB3)),
  ('Train', Color(0XFF7B68EE)),
  ('Truck', Color(0XFFFF1493)),
  ('Boat', Color(0XFF90EE90)),
  ('Traffic light', Color(0XFFB0E0E6)),
  ('Fire hydrant', Color(0XFFDDA0DD)),
  ('Stop sign', Color(0XFF6495ED)),
  ('Parking meter', Color(0XFFFFFF54)),
  ('Bench', Color(0XFFFA8072)),
  ('Bird', Color(0XFFF0E68C)),
  ('Cat', Color(0XFFDB7093)),
  ('Dog', Color(0XFFFF00FF)),
  ('Horse', Color(0XFFB0C4DE)),
  ('Sheep', Color(0XFFD8BFD8)),
  ('Cow', Color(0XFFFF6347)),
  ('Elephant', Color(0XFFADFF2F)),
  ('Bear', Color(0XFF0000FF)),
  ('Zebra', Color(0XFF9370DB)),
  ('Giraffe', Color(0XFFF4A460)),
  ('Backpack', Color(0XFF00BFFF)),
  ('Umbrella', Color(0XFF00FFFF)),
  ('Handbag', Color(0XFFDC143C)),
  ('Tie', Color(0XFFE9967A)),
  ('Suitcase', Color(0XFF4169E1)),
  ('Frisbee', Color(0XFF00FF7F)),
  ('Skis', Color(0XFF8A2BE2)),
  ('Snowboard', Color(0XFF00FA9A)),
  ('Sports ball', Color(0XFFBA55D3)),
  ('Kite', Color(0XFF00FF00)),
  ('Baseball bat', Color(0XFF40E0D0)),
  ('Baseball glove', Color(0XFFDEB887)),
  ('Skateboard', Color(0XFF7CFC00)),
  ('Surfboard', Color(0XFF0000CD)),
  ('Tennis racket', Color(0XFFC71585)),
  ('Bottle', Color(0XFFFFFF00)),
  ('Wine glass', Color(0XFFFFD700)),
  ('Cup', Color(0XFFFFA500)),
  ('Fork', Color(0XFFFF8C00)),
  ('Knife', Color(0XFFFF0000)),
  ('Spoon', Color(0XFF9932CC)),
  ('Bowl', Color(0XFF66CDAA)),
  ('Banana', Color(0XFFB03060)),
  ('Apple', Color(0XFF8B008B)),
  ('Sandwich', Color(0XFF8FBC8F)),
  ('Orange', Color(0XFFDAA520)),
  ('Broccoli', Color(0XFF32CD32)),
  ('Carrot', Color(0XFF4B0082)),
  ('Hot dog', Color(0XFF00008B)),
  ('Pizza', Color(0XFFCD5C5C)),
  ('Donut', Color(0XFF20B2AA)),
  ('Cake', Color(0XFF9ACD32)),
  ('Chair', Color(0XFFD2691E)),
  ('Sofa', Color(0XFF4682B4)),
  ('Potted plant', Color(0XFFBDB76B)),
  ('Bed', Color(0XFF008080)),
  ('Dining table', Color(0XFF663399)),
  ('Toilet', Color(0XFFBC8F8F)),
  ('Tv monitor', Color(0XFF3CB371)),
  ('Laptop', Color(0XFF778899)),
  ('Mouse', Color(0XFF5F9EA0)),
  ('Remote', Color(0XFFB22222)),
  ('Keyboard', Color(0XFF483D8B)),
  ('Cell phone', Color(0XFF808000)),
  ('Microwave', Color(0XFF006400)),
  ('Oven', Color(0XFF191970)),
  ('Toaster', Color(0XFF800000)),
  ('Sink', Color(0XFF228B22)),
  ('Refrigerator', Color(0XFF2E8B57)),
  ('Book', Color(0XFF6B8E23)),
  ('Clock', Color(0XFF8B4513)),
  ('Vase', Color(0XFF556B2F)),
  ('Scissors', Color(0XFF2F4F4F)),
  ('Teddy bear', Color(0XFFD3D3D3)),
  ('Hair drier', Color(0XFFA9A9A9)),
  ('Toothbrush', Color(0XFF696969)),
];

main.dart

import 'package:flutter/material.dart';
import 'package:yolo_flutter/home_page.dart';

void main() {
  runApp(const MyApp());
}

class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return const MaterialApp(
      debugShowCheckedModeBanner: false,
      home: HomePage(),
    );
  }
}

nms.dart

import 'dart:math';

(List<int>, List<List<double>>, List<double>) nms(
  List<List<double>> rawOutput, {
  double confidenceThreshold = 0.7,
  double iouThreshold = 0.4,
  bool agnostic = false,
}) {
  List<int> bestClasses = [];
  List<double> bestScores = [];

  List<int> boxesToSave = [];

  // Take the argmax to the determine the best classes and scores
  for (int i = 0; i < 8400; i++) {
    double bestScore = 0;
    int bestCls = -1;
    for (int j = 4; j < 84; j++) {
      double clsScore = rawOutput[j][i];
      if (clsScore > bestScore) {
        bestScore = clsScore;
        bestCls = j - 4;
      }
    }
    if (bestScore > confidenceThreshold) {
      bestClasses.add(bestCls);
      bestScores.add(bestScore);
      boxesToSave.add(i);
    }
  }

  // Get rid of boxes below confidence threshold
  List<List<double>> candidateBoxes = [];
  for (var index in boxesToSave) {
    List<double> savedBox = [];
    for (int i = 0; i < 4; i++) {
      savedBox.add(rawOutput[i][index]);
    }
    candidateBoxes.add(savedBox);
  }

  var sortedBestScores = List.from(bestScores);
  sortedBestScores.sort((a, b) => -a.compareTo(b));
  List<int> argSortList =
      sortedBestScores.map((e) => bestScores.indexOf(e)).toList();

  List<int> sortedBestClasses = [];
  List<List<double>> sortedCandidateBoxes = [];
  for (var index in argSortList) {
    sortedBestClasses.add(bestClasses[index]);
    sortedCandidateBoxes.add(candidateBoxes[index]);
  }

  List<List<double>> finalBboxes = [];
  List<double> finalScores = [];
  List<int> finalClasses = [];

  while (sortedCandidateBoxes.isNotEmpty) {
    var bbox1xywh = sortedCandidateBoxes.removeAt(0);
    finalBboxes.add(bbox1xywh);
    var bbox1xyxy = xywh2xyxy(bbox1xywh);
    finalScores.add(sortedBestScores.removeAt(0));
    var class1 = sortedBestClasses.removeAt(0);
    finalClasses.add(class1);

    List<int> indexesToRemove = [];
    for (int i = 0; i < sortedCandidateBoxes.length; i++) {
      if ((agnostic || class1 == sortedBestClasses[i]) &&
          computeIou(bbox1xyxy, xywh2xyxy(sortedCandidateBoxes[i])) >
              iouThreshold) {
        indexesToRemove.add(i);
      }
    }
    for (var index in indexesToRemove.reversed) {
      sortedCandidateBoxes.removeAt(index);
      sortedBestClasses.removeAt(index);
      sortedBestScores.removeAt(index);
    }
  }
  return (finalClasses, finalBboxes, finalScores);
}

List<double> xywh2xyxy(List<double> bbox) {
  double halfWidth = bbox[2] / 2;
  double halfHeight = bbox[3] / 2;
  return [
    bbox[0] - halfWidth,
    bbox[1] - halfHeight,
    bbox[0] + halfWidth,
    bbox[1] + halfHeight,
  ];
}

/// Computes the intersection over union between two bounding boxes encoded with
/// the xyxy format.
double computeIou(List<double> bbox1, List<double> bbox2) {
  assert(bbox1[0] < bbox1[2]);
  assert(bbox1[1] < bbox1[3]);
  assert(bbox2[0] < bbox2[2]);
  assert(bbox2[1] < bbox2[3]);

  // Determine the coordinate of the intersection rectangle
  double xLeft = max(bbox1[0], bbox2[0]);
  double yTop = max(bbox1[1], bbox2[1]);
  double xRight = min(bbox1[2], bbox2[2]);
  double yBottom = min(bbox1[3], bbox2[3]);

  if (xRight < xLeft || yBottom < yTop) {
    return 0;
  }
  double intersectionArea = (xRight - xLeft) * (yBottom - yTop);
  double bbox1Area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1]);
  double bbox2Area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1]);

  double iou = intersectionArea / (bbox1Area + bbox2Area - intersectionArea);
  assert(iou >= 0 && iou <= 1);
  return iou;
}

yolo.dart

import 'package:dartcv4/dartcv.dart' as cv;
import 'package:flutter/foundation.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:yolo_flutter/nms.dart';

class YoloModel {
  final String modelPath;
  final int inWidth;
  final int inHeight;
  final int numClasses;
  Interpreter? _interpreter;

  YoloModel(
    this.modelPath,
    this.inWidth,
    this.inHeight,
    this.numClasses,
  );

  Future<void> init() async {
    _interpreter = await Interpreter.fromAsset(modelPath);
  }

  List<List<double>> infer(cv.Mat image) {
    assert(_interpreter != null, 'The model must be initialized');

    final imgResized = cv.resize(image, (inWidth, inHeight));
    final imgRGB = cv.cvtColor(imgResized, cv.COLOR_BGR2RGB);

    // Normalize to 0-1 and convert to Float32
    final imgFloat = imgRGB.convertTo(cv.MatType.CV_32FC3, alpha: 1.0 / 255.0);

    // Get data
    final dataBytes = imgFloat.data;
    final Float32List floatData = Float32List.view(dataBytes.buffer);
    final Uint8List imgUint8 = Uint8List.view(floatData.buffer);

    // output shape:
    // 1 : batch size
    // 4 + 80: left, top, right, bottom and probabilities for each class
    // 8400: num predictions
    final output = [
      List<List<double>>.filled(4 + numClasses, List<double>.filled(8400, 0))
    ];
    int predictionTimeStart = DateTime.now().millisecondsSinceEpoch;
    _interpreter!.run(imgUint8, output);
    debugPrint(
        'Prediction time: ${DateTime.now().millisecondsSinceEpoch - predictionTimeStart} ms');

    // Dispose
    imgResized.dispose();
    imgRGB.dispose();
    imgFloat.dispose();

    return output[0];
  }

  (List<int>, List<List<double>>, List<double>) postprocess(
    List<List<double>> unfilteredBboxes,
    int imageWidth,
    int imageHeight, {
    double confidenceThreshold = 0.7,
    double iouThreshold = 0.1,
    bool agnostic = false,
  }) {
    List<int> classes;
    List<List<double>> bboxes;
    List<double> scores;
    int nmsTimeStart = DateTime.now().millisecondsSinceEpoch;
    (classes, bboxes, scores) = nms(
      unfilteredBboxes,
      confidenceThreshold: confidenceThreshold,
      iouThreshold: iouThreshold,
      agnostic: agnostic,
    );
    debugPrint(
        'NMS time: ${DateTime.now().millisecondsSinceEpoch - nmsTimeStart} ms');
    for (var bbox in bboxes) {
      bbox[0] *= imageWidth;
      bbox[1] *= imageHeight;
      bbox[2] *= imageWidth;
      bbox[3] *= imageHeight;
    }
    return (classes, bboxes, scores);
  }

  (List<int>, List<List<double>>, List<double>) inferAndPostprocess(
    cv.Mat image, {
    double confidenceThreshold = 0.7,
    double iouThreshold = 0.1,
    bool agnostic = false,
  }) =>
      postprocess(
        infer(image),
        image.cols,
        image.rows,
        confidenceThreshold: confidenceThreshold,
        iouThreshold: iouThreshold,
        agnostic: agnostic,
      );
}
