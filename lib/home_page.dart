import 'dart:math';

import 'dart:async';
import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:yolo_flutter/bbox.dart';
import 'package:yolo_flutter/labels.dart';
import 'package:yolo_flutter/yolo.dart';
import 'package:yolo_flutter/detector_config.dart';

class HomePage extends StatefulWidget {
  const HomePage({super.key});

  @override
  State<HomePage> createState() => _HomePageState();
}

class _HomePageState extends State<HomePage> {
  static const inModelWidth = DetectorConfig.inputSize;
  static const inModelHeight = DetectorConfig.inputSize;
  static const numClasses = DetectorConfig.numClasses;

  static const double maxImageWidgetHeight = 400;

  final YoloModel model = YoloModel(
    'assets/models/yolov8n.tflite',
    inModelWidth,
    inModelHeight,
    numClasses,
  );
  CameraController? _controller;
  bool _isDetecting = false;
  bool _isModelLoaded = false;
  String? _error;
  double confidenceThreshold = DetectorConfig.confidenceThreshold; // FIX 2
  double iouThreshold = DetectorConfig.iouThreshold;
  bool agnosticNMS = false;

  List<List<double>>? inferenceOutput;
  List<int> classes = [];
  List<List<double>> bboxes = [];
  List<double> scores = [];

  int imageWidth = 640;
  int imageHeight = 640;

  @override
  void initState() {
    super.initState();
    _initializeApp();
  }

  Future<void> _initializeApp() async {
    try {
      await model.init();
      setState(() {
        _isModelLoaded = true;
      });
      await _initializeCamera();
    } catch (e) {
      setState(() {
        _error = 'Initialization failed: $e';
      });
    }
  }

  Future<void> _initializeCamera() async {
    final cameras = await availableCameras();
    _controller = CameraController(cameras[0], ResolutionPreset.high);
    await _controller!.initialize();
    _controller!.startImageStream(_processCameraImage);
    imageWidth = _controller!.value.previewSize!.width.toInt();
    imageHeight = _controller!.value.previewSize!.height.toInt();
    setState(() {});
  }

  void _processCameraImage(CameraImage image) async {
    if (_isDetecting || !_isModelLoaded) return;
    _isDetecting = true;
    try {
      final cameraMat = YoloModel.cameraImageToBgrMat(image);
      final output = model.infer(cameraMat);
      double maxScore = 0.0;
      for (int cls = 4; cls < 84; cls++) {
        for (int i = 0; i < 8400; i++) {
          maxScore = max(maxScore, output[cls][i]);
        }
      }
      debugPrint('Max cls score: ${maxScore.toStringAsFixed(3)}');
      cameraMat.dispose();
      updatePostprocess(output);
    } catch (e) {
      debugPrint('Inference error: $e');
    } finally {
      _isDetecting = false;
    }
  }

  @override
  Widget build(BuildContext context) {
    final double displayWidth = MediaQuery.of(context).size.width;

    const textPadding = EdgeInsets.symmetric(horizontal: 16);

    double resizeFactor = 1.0;

    if (imageWidth > 0 && imageHeight > 0) {
      final k1 = displayWidth / imageWidth;
      final k2 = maxImageWidgetHeight / imageHeight;
      resizeFactor = min(k1, k2);
    }

    // FIX 3: Fix bounding box scaling for normalized coordinates
    List<Bbox> bboxesWidgets = [];
    for (int i = 0; i < bboxes.length; i++) {
      final box = bboxes[i];
      // bboxes are now normalized (0-1), convert to pixels
      final scaledBox = [
        box[0] * imageWidth * resizeFactor, // center x in pixels
        box[1] * imageHeight * resizeFactor, // center y in pixels
        box[2] * imageWidth * resizeFactor, // width in pixels
        box[3] * imageHeight * resizeFactor, // height in pixels
      ];

      final boxClass = classes[i];
      final label = labels[boxClass];

      // FIX 10: Prevent invisible boxes
      if (scaledBox[2] <= 1 || scaledBox[3] <= 1) continue;

      bboxesWidgets.add(
        Bbox(
          scaledBox[0],
          scaledBox[1],
          scaledBox[2],
          scaledBox[3],
          label.$1,
          scores[i],
          label.$2,
        ),
      );
    }

    if (_error != null) {
      return Scaffold(
        appBar: AppBar(title: const Text('YOLO Live')),
        body: Center(
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: [
              const Icon(Icons.error, size: 64, color: Colors.red),
              const SizedBox(height: 16),
              Text('Error: $_error'),
              ElevatedButton(
                onPressed: () {
                  setState(() {
                    _error = null;
                    _controller?.dispose();
                    _controller = null;
                    _isModelLoaded = false;
                    _initializeApp();
                  });
                },
                child: const Text('Retry'),
              ),
            ],
          ),
        ),
      );
    }

    return Scaffold(
      appBar: AppBar(title: const Text('YOLO Live')),
      body: ListView(
        children: [
          SizedBox(
            height: maxImageWidgetHeight,
            child: !_isModelLoaded
                ? const Center(child: CircularProgressIndicator())
                : _controller != null && _controller!.value.isInitialized
                    ? Stack(
                        fit: StackFit.expand,
                        children: [
                          CameraPreview(_controller!),
                          ...bboxesWidgets,
                        ],
                      )
                    : const Center(child: CircularProgressIndicator()),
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

  void updatePostprocess([List<List<double>>? output]) {
    if (output != null) {
      inferenceOutput = output;
    }
    if (inferenceOutput == null) {
      return;
    }
    final (newClasses, newBboxes, newScores) = model.postprocess(
      inferenceOutput!,
      imageWidth,
      imageHeight,
      confidenceThreshold: confidenceThreshold,
      iouThreshold: iouThreshold,
      agnostic: agnosticNMS,
    );
    // FIX 8: Always update detections, even if empty
    debugPrint('Detected ${newBboxes.length} bboxes');
    setState(() {
      classes = newClasses;
      bboxes = newBboxes;
      scores = newScores;
    });
  }

  @override
  void dispose() {
    _controller?.dispose();
    super.dispose();
  }
}
