import 'dart:io';

import 'package:camera/camera.dart';
import 'package:dartcv4/dartcv.dart' as cv;
import 'package:flutter/foundation.dart';
import 'package:tflite_flutter/tflite_flutter.dart';
import 'package:yolo_flutter/nms.dart';
import 'package:yolo_flutter/detector_config.dart';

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
    // FIX 9: Verify model load
    debugPrint('INPUT SHAPE: ${_interpreter!.getInputTensor(0).shape}');
    debugPrint('OUTPUT SHAPE: ${_interpreter!.getOutputTensor(0).shape}');
  }

  /// Converts CameraImage to BGR cv.Mat ready for infer()
  /// Converts CameraImage to BGR cv.Mat ready for infer()
  static cv.Mat cameraImageToBgrMat(CameraImage image) {
    if (Platform.isAndroid) {
      // Android NV21 (YUV420SP)
      final int width = image.width;
      final int height = image.height;
      final Uint8List yPlane = image.planes[0].bytes;
      final Uint8List uvPlane = image.planes[1].bytes;
      final int nv21Length = height * width * 3 ~/ 2;
      final Uint8List nv21 = Uint8List(nv21Length);
      nv21.setRange(0, height * width, yPlane);
      nv21.setRange(height * width, nv21Length, uvPlane);
      var yuvMat = cv.Mat.zeros(height, width, cv.MatType.CV_8UC1);
      yuvMat.data.setRange(0, nv21Length, nv21);
      var bgrMat = cv.cvtColor(yuvMat, cv.COLOR_YUV2BGR_NV21);
      yuvMat.dispose();
      return bgrMat;
    } else if (Platform.isIOS) {
      // iOS BGRA8888
      final Uint8List bytes = image.planes[0].bytes;
      var bgraMat = cv.Mat.zeros(image.height, image.width, cv.MatType.CV_8UC4);
      bgraMat.data.setRange(0, bytes.length, bytes);
      var bgrMat = cv.cvtColor(bgraMat, cv.COLOR_BGRA2BGR);
      bgraMat.dispose();
      return bgrMat;
    } else {
      throw UnimplementedError(
          'Platform ${Platform.operatingSystem} not supported');
    }
  }

  List<List<double>> infer(cv.Mat image) {
    assert(_interpreter != null, 'The model must be initialized');
    debugPrint('Infer input shape: ${image.rows}x${image.cols}');

    final imgResized = cv.resize(image, (inWidth, inHeight));
    final imgRGB = cv.cvtColor(imgResized, cv.COLOR_BGR2RGB);

    final imgFloat = imgRGB.convertTo(cv.MatType.CV_32FC3, alpha: 1.0 / 255.0);

    final dataBytes = imgFloat.data;
    final Float32List floatData = Float32List.view(dataBytes.buffer);
    final Uint8List imgUint8 = Uint8List.view(floatData.buffer);

    final output = [
      List<List<double>>.filled(4 + numClasses, List<double>.filled(8400, 0))
    ];
    int predictionTimeStart = DateTime.now().millisecondsSinceEpoch;
    _interpreter!.run(imgUint8, output);
    debugPrint(
        'Prediction time: ${DateTime.now().millisecondsSinceEpoch - predictionTimeStart} ms');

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
    // FIX 7: Keep coordinates normalized (0-1), don't scale them here
    // UI layer handles the scaling to screen dimensions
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
