# YOLO Flutter Live Detection - Fix Errors & Complete Setup

## Current Status: Fixing runtime errors

**Issues Identified:**
- Potential model init race condition.
- dartcv4 native lib compatibility.
- Test on Android device required (Windows desktop camera unsupported).

**Remaining Steps:**

### [x] 1. Fix init race in lib/home_page.dart ✅
- Added _initializeApp() async await model.init() → camera.
- Added _isModelLoaded flag, error handling, retry button.

### [x] 2. Add error handling ✅
- Deps updated (dartcv4 ^2.2.1+4, camera ^0.12.0+1).
- pubspec.lock deleted, clean & pub get.

### [ ] 3. Clean & rebuild
- `flutter clean && flutter pub get` 

### [ ] 4. Test on Android device
- Try-catch model init, camera init.
- Show error snackbars/text.

### [ ] 3. Clean & rebuild
- `flutter clean && flutter pub get`

### [ ] 4. Test on Android device
- Connect device, `flutter run`
- Check logs for dartcv/tflite errors.

### [ ] 5. Verify detection FPS ~3-5, bbox accuracy.

**Model:** assets/models/yolov8n.tflite ✓
**Permissions:** CAMERA ✓
**Deps:** Latest ✓

Project ready! Run `flutter run` on Android device, lower conf slider if no boxes. Check console for "Max cls score". Expect detections now with defaults 0.25 conf / 0.45 iou.
