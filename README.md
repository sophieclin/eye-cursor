# Eye Cursor

Hands-free mouse for macOS: your **eyes move the cursor** (webcam + MediaPipe) and a
**jaw clench** (AirPods motion sensors) clicks. Early work in progress.

## How it works
- Webcam: MediaPipe Face Landmarker gives eye-gaze scores and head pose; a short
  calibration (look at dots) fits those to screen positions.
- AirPods (Pro / 3 / 4 / Max): CoreMotion reports head motion; a jaw clench shows up
  as a small acceleration spike. Tilting your head pauses or quits.
- Fallback click: a long blink.

## Setup
```
python3 -m venv .venv
.venv/bin/pip install mediapipe opencv-python numpy pyobjc-framework-Quartz \
    pyobjc-framework-CoreMotion pyobjc-framework-ApplicationServices
# build the launcher app (needed so macOS shows camera / motion permission prompts)
clang -fobjc-arc -framework AVFoundation -framework Foundation \
    launcher/launcher.m -o EyeCursor.app/Contents/MacOS/run
chmod +x EyeCursor.app/Contents/MacOS/start.sh
codesign --force --deep -s - EyeCursor.app
open EyeCursor.app          # log: /tmp/eye_cursor.log
```
Then allow **Camera**, **Motion & Fitness**, and add `EyeCursor.app` under
**Privacy & Security > Accessibility** (re-add it after every rebuild).

## Controls
| Action | Gesture |
|---|---|
| Click | jaw clench, or a long blink |
| Pause / resume | tilt head left ~1.5 s, or close eyes 1.5-3 s |
| Quit | tilt head right ~1.5 s, or close eyes 3 s |

## Status
Webcam gaze accuracy is roughly 100-200 px, which is not enough for small targets
yet. Snapping to Dock icons and a quick recenter gesture are next.
