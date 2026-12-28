/// Centralized configuration for object detection
class DetectorConfig {
  // Model dimensions
  static const int inputSize = 640;
  static const int numClasses = 80;

  // Default detection thresholds
  static const double confidenceThreshold =
      0.01; // FIX 2: Lowered from 0.25 to 0.01
  static const double iouThreshold = 0.45;

  // Debug settings
  static bool showTestBox = true; // FIX 4: Enable test box for UI verification
  static bool enableDebugLogs = true;

  // Model output format support
  static const bool supportFormat1 = true; // [1, 8400, 84]
  static const bool supportFormat2 = true; // [1, 84, 8400]
}
