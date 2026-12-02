"""Hands-free cursor: iris moves the pointer; a jaw clench (AirPods) or a
slightly long blink clicks.

Run (needs camera / motion / accessibility permissions -> use the app wrapper):
    open EyeCursor.app          (log: /tmp/eye_cursor.log)

Ways to stop it WITHOUT pointing at anything:
    - tilt your head to the RIGHT and hold ~1.5s   (AirPods)
    - close your eyes for 3 seconds
    - Ctrl+C in a terminal, or q / Esc if the preview window is on
Pause / resume:
    - tilt your head to the LEFT and hold ~1.5s    (AirPods)
    - close your eyes for ~1.5-3s, or press p in the preview window
Recalibrate: press c in the preview window (run with --preview).
"""
import collections
import math
import os
import subprocess
import sys
import time

import cv2
import mediapipe as mp
import numpy as np
import Quartz
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "face_landmarker.task")
PREVIEW = "--preview" in sys.argv
PREVIEW_WIN = "eye cursor"

# ---- Tunable settings -------------------------------------------------------
SMOOTHING_MIN_CUTOFF = 0.6   # lower = steadier when still (less jitter)
SMOOTHING_BETA = 0.02        # higher = less lag when moving fast
BLINK_CLOSED_RATIO = 0.19    # eye-aspect-ratio below this = eye closed
CLICK_MIN_S = 0.40           # blink must last at least this long to click
CLICK_MAX_S = 1.20           # ...but not longer (that's just resting eyes)
CLICK_COOLDOWN_S = 0.6
PAUSE_MIN_S = 1.5            # eyes closed this long (but < QUIT) toggles pause
QUIT_CLOSED_S = 3.0          # keep eyes closed this long to quit

# Calibration: 5 columns x 3 rows, reaching close to the screen edges.
CAL_XS = (0.06, 0.28, 0.5, 0.72, 0.94)
CAL_YS = (0.08, 0.45, 0.82, 0.97)   # bottom rows cover the Dock
CALIBRATION_POINTS = [(x, y) for y in CAL_YS for x in CAL_XS]
CALIBRATION_DWELL_S = 1.5    # per dot; first 0.6s ignored while eyes settle
CALIBRATION_SETTLE_S = 0.6
CAL_MIN_FRAMES = 8           # need this many good frames at a dot, else skip it
VERIFY_POINTS = [(0.4, 0.25), (0.62, 0.4), (0.35, 0.7), (0.78, 0.65), (0.18, 0.35), (0.45, 0.9)]
BLINK_SCORE = 0.55           # MediaPipe blink score (0..1) above this on BOTH eyes = closed
EYE_PAUSE_GRACE_S = 5.0     # ignore the close-eyes-to-pause gesture this long after start
CAL_MIN_EAR = 0.08          # calibration only drops frames that are clearly blinks
CLOSED_FRACTION = 0.55       # "closed" = eye openness below this fraction of your normal

# AirPods jaw-clench detection (tune using the numbers printed in the log)
CLENCH_ACC = 0.025           # acceleration spike needed to count as a clench
CLENCH_MAX_ROT = 0.45        # ...but not if the head is rotating this fast
CLENCH_CALM_ROT = 0.35       # head must have been fairly calm (rotation below this) just before
CLENCH_COOLDOWN_S = 0.7
TILT_RAD = 0.6               # ~34 degrees of head roll
TILT_HOLD_S = 1.5
# -----------------------------------------------------------------------------

# MediaPipe face landmark indices (468 mesh points + iris centres)
LEFT_IRIS, RIGHT_IRIS = 468, 473
L_EYE = dict(outer=33, inner=133, top=159, bottom=145)
R_EYE = dict(outer=263, inner=362, top=386, bottom=374)
NOSE_TIP = 1


def log(*a):
    print(*a, flush=True)


def beep(name):
    """Audible feedback (the preview window is off, so sound is how you know what happened)."""
    try:
        subprocess.Popen(["afplay", "/System/Library/Sounds/%s.aiff" % name],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


def announce_pause(paused):
    log("Paused." if paused else "Resumed.")
    beep("Basso" if paused else "Pop")


def do_click(pos, how):
    click(int(pos[0]), int(pos[1]))
    log("CLICK (%s) at %d,%d" % (how, pos[0], pos[1]))
    beep("Tink")


def check_accessibility():
    """Posting clicks needs Accessibility permission; moving the cursor does not."""
    try:
        from ApplicationServices import AXIsProcessTrustedWithOptions, kAXTrustedCheckOptionPrompt
    except ImportError:
        log("Accessibility: can't check (pyobjc-framework-ApplicationServices missing).")
        return
    ok = AXIsProcessTrustedWithOptions({kAXTrustedCheckOptionPrompt: True})
    if ok:
        log("Accessibility permission: granted.")
    else:
        log("Accessibility permission: NOT GRANTED -- the cursor will move but clicks are "
            "silently ignored. Enable it in System Settings > Privacy & Security > Accessibility.")


class AirPods:
    """Reads AirPods motion on a background queue: jaw clenches + head roll."""

    def __init__(self):
        self.ok = False
        self.clenches = 0
        self.roll = 0.0
        self.last_sample = 0.0
        self._hist = collections.deque(maxlen=80)
        self._last_clench = 0.0
        self._last_reject_log = 0.0
        try:
            import CoreMotion as cm
            from Foundation import NSOperationQueue
        except ImportError:
            log("AirPods: pyobjc-framework-CoreMotion not installed -- webcam only.")
            return
        self._mgr = cm.CMHeadphoneMotionManager.alloc().init()
        if not self._mgr.isDeviceMotionAvailable():
            log("AirPods: motion not available -- webcam only.")
            return
        self._queue = NSOperationQueue.alloc().init()
        self._mgr.startDeviceMotionUpdatesToQueue_withHandler_(self._queue, self._on_motion)
        self.ok = True

    @property
    def worn(self):
        return self.ok and time.monotonic() - self.last_sample < 0.5

    def stop(self):
        if self.ok:
            self._mgr.stopDeviceMotionUpdates()

    def take_clench(self):
        """True once per detected clench."""
        if self.clenches:
            self.clenches = 0
            return True
        return False

    def _on_motion(self, motion, error):
        if error is not None or motion is None:
            return
        t = time.monotonic()
        a, r = motion.userAcceleration(), motion.rotationRate()
        acc = math.sqrt(a.x ** 2 + a.y ** 2 + a.z ** 2)
        rot = math.sqrt(r.x ** 2 + r.y ** 2 + r.z ** 2)
        self.roll = motion.attitude().roll()
        self.last_sample = t
        self._hist.append((t, acc, rot))
        if acc < CLENCH_ACC or t - self._last_clench < CLENCH_COOLDOWN_S:
            return
        before = [rr for tt, _, rr in self._hist if t - 0.5 <= tt <= t - 0.12]
        calm = len(before) >= 5 and max(before) < CLENCH_CALM_ROT
        if calm and rot < CLENCH_MAX_ROT:
            self._last_clench = t
            self.clenches += 1
            log("clench  acc=%.3f rot=%.3f calm_before=%.3f" % (acc, rot, max(before)))
        elif t - self._last_reject_log > 0.5:
            self._last_reject_log = t
            log("ignored spike (head moving)  acc=%.3f rot=%.3f before=%s"
                % (acc, rot, "%.3f" % max(before) if before else "n/a"))


def make_landmarker():
    opts = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    return vision.FaceLandmarker.create_from_options(opts)


def detect(face, frame, t):
    """Return (landmarks, aux) for the first face, or (None, None).

    aux = {"blend": {name: score}, "mat": 4x4 head-pose matrix} (either may be missing).
    """
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    res = face.detect_for_video(img, int(t * 1000))
    if not res.face_landmarks:
        return None, None
    aux = {}
    if res.face_blendshapes:
        aux["blend"] = {c.category_name: c.score for c in res.face_blendshapes[0]}
    if res.facial_transformation_matrixes:
        aux["mat"] = np.array(res.facial_transformation_matrixes[0])
    return res.face_landmarks[0], aux


def screen_size():
    d = Quartz.CGMainDisplayID()
    return Quartz.CGDisplayPixelsWide(d), Quartz.CGDisplayPixelsHigh(d)


def move_cursor(x, y):
    Quartz.CGWarpMouseCursorPosition((x, y))
    ev = Quartz.CGEventCreateMouseEvent(None, Quartz.kCGEventMouseMoved, (x, y), 0)
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


def click(x, y):
    for t in (Quartz.kCGEventLeftMouseDown, Quartz.kCGEventLeftMouseUp):
        ev = Quartz.CGEventCreateMouseEvent(None, t, (x, y), Quartz.kCGMouseButtonLeft)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)


class OneEuro:
    """One Euro filter: strong smoothing when still, low lag when moving."""

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x_prev = self.dx_prev = self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x, t):
        if self.t_prev is None:
            self.x_prev, self.dx_prev, self.t_prev = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t_prev, 1e-3)
        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1 - a_d) * self.dx_prev
        cutoff = self.min_cutoff + self.beta * np.linalg.norm(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1 - a) * self.x_prev
        self.x_prev, self.dx_prev, self.t_prev = x_hat, dx_hat, t
        return x_hat


def _pt(lm, i, w, h):
    return np.array([lm[i].x * w, lm[i].y * h])


def eye_ratio(lm, eye, w, h):
    """Eye aspect ratio: ~0.3 open, <0.19 closed."""
    v = np.linalg.norm(_pt(lm, eye["top"], w, h) - _pt(lm, eye["bottom"], w, h))
    hz = np.linalg.norm(_pt(lm, eye["outer"], w, h) - _pt(lm, eye["inner"], w, h))
    return v / max(hz, 1e-6)


def gaze_features(lm, w, h, aux=None):
    """8 features: [iris x, iris y, nose x, nose y, gaze h, gaze v, head yaw, head pitch].

    Iris-in-eye alone is tiny and noisy, so we add the nose position to capture head
    turns. MediaPipe's own eye-look scores (gaze h/v) and head-pose angles are extra,
    usually steadier, signals; calibration decides which set predicts best.
    """
    aux = aux or {}
    b = aux.get("blend") or {}
    g = lambda k: b.get(k, 0.0)
    gh = (g("eyeLookInLeft") + g("eyeLookOutRight") - g("eyeLookOutLeft") - g("eyeLookInRight")) / 2
    gv = (g("eyeLookUpLeft") + g("eyeLookUpRight") - g("eyeLookDownLeft") - g("eyeLookDownRight")) / 2
    yaw = pitch = 0.0
    if "mat" in aux:
        R = aux["mat"][:3, :3]
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2]))
    feats = []
    for iris, eye in ((LEFT_IRIS, L_EYE), (RIGHT_IRIS, R_EYE)):
        o, i = _pt(lm, eye["outer"], w, h), _pt(lm, eye["inner"], w, h)
        t, b = _pt(lm, eye["top"], w, h), _pt(lm, eye["bottom"], w, h)
        p = _pt(lm, iris, w, h)
        ax = i - o
        fx = np.dot(p - o, ax) / max(np.dot(ax, ax), 1e-6)
        mid_y = (t[1] + b[1]) / 2
        fy = (p[1] - mid_y) / max(np.linalg.norm(ax), 1e-6)
        feats.append((fx, fy))
    fx, fy = np.mean(feats, axis=0)
    nose = _pt(lm, NOSE_TIP, w, h) / np.array([w, h])
    return np.array([fx, fy, nose[0], nose[1], gh, gv, yaw, pitch])


MODES = ("classic", "full", "blend")


def poly(f, mode="classic"):
    x, y, nx, ny, gh, gv, yaw, pitch = f
    if mode == "classic":      # iris landmarks + nose (the original feature set)
        return np.array([1, x, y, nx, ny, x * y, x * x, y * y])
    if mode == "blend":        # MediaPipe gaze scores + head pose only
        return np.array([1, gh, gv, yaw, pitch, gh * gv, gh * gh, gv * gv])
    return np.array([1, x, y, nx, ny, gh, gv, yaw, pitch, gh * gv, gh * gh, gv * gv])  # full


class GazeModel:
    """Ridge regression on STANDARDIZED features.

    The iris-in-eye signals vary by only ~0.02 while head-position features vary by
    ~0.3, so without standardizing, the ridge penalty crushes the signal we need.
    """

    def __init__(self, samples, mode="classic", ridge=1.0):
        self.mode = mode
        self.offset = np.zeros(2)   # drift correction in screen px, set after verification
        X = np.array([poly(f, mode) for f, _ in samples])
        Y = np.array([t for _, t in samples])
        self.mu = X[:, 1:].mean(axis=0)
        self.sd = X[:, 1:].std(axis=0) + 1e-9
        Z = np.hstack([np.ones((len(X), 1)), (X[:, 1:] - self.mu) / self.sd])
        pen = np.diag([0.0] + [ridge] * (Z.shape[1] - 1))  # don't penalize the bias
        self.W = np.linalg.solve(Z.T @ Z + pen, Z.T @ Y)

    def predict(self, f):
        x = poly(f, self.mode)
        z = np.concatenate([[1.0], (x[1:] - self.mu) / self.sd])
        return z @ self.W + self.offset


def loo_error(samples, mode):
    """Leave-one-out: fit without each dot, then see how far off it lands on that dot."""
    errs = []
    for i in range(len(samples)):
        rest = samples[:i] + samples[i + 1:]
        m = GazeModel(rest, mode)
        errs.append(np.linalg.norm(m.predict(samples[i][0]) - samples[i][1]))
    return float(np.mean(errs))


def fit(samples):
    """Fit every feature set, keep the one with the lowest held-out (leave-one-out) error."""
    scores = {m: loo_error(samples, m) for m in MODES}
    best = min(scores, key=scores.get)
    log("held-out error per feature set: %s -> using '%s'"
        % (", ".join("%s %.0f px" % (m, e) for m, e in scores.items()), best))
    return GazeModel(samples, best)


def calibrate(cap, face, sw, sh):
    """Show dots, take the MEDIAN features per dot (robust to blinks/glitches)."""
    win = "calibration"
    cv2.namedWindow(win, cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    samples = []
    verify = []   # fresh dots shown after the main grid, to measure real accuracy / bias
    ears = []
    for idx, (px, py) in enumerate(CALIBRATION_POINTS + VERIFY_POINTS):
        start = time.time()
        frames = []
        while time.time() - start < CALIBRATION_DWELL_S:
            ok, frame = cap.read()
            if not ok:
                continue
            canvas = np.zeros((sh, sw, 3), np.uint8)
            prog = (time.time() - start) / CALIBRATION_DWELL_S
            cv2.circle(canvas, (int(px * sw), int(py * sh)), 28, (255, 255, 255), 2)
            cv2.circle(canvas, (int(px * sw), int(py * sh)), int(28 * (1 - prog)) + 3,
                       (0, 200, 255), -1)
            cv2.putText(canvas, "Look at the dot (keep your head fairly still)",
                        (sw // 2 - 330, sh // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (200, 200, 200), 2)
            cv2.imshow(win, canvas)
            cv2.waitKey(1)
            if time.time() - start < CALIBRATION_SETTLE_S:
                continue
            lm, aux = detect(face, frame, time.monotonic())
            if lm:
                h, w = frame.shape[:2]
                ear = min(eye_ratio(lm, L_EYE, w, h), eye_ratio(lm, R_EYE, w, h))
                ears.append(ear)
                # lenient: looking down narrows the eyes without being a blink
                if ear > CAL_MIN_EAR:
                    frames.append(gaze_features(lm, w, h, aux))
        if len(frames) >= CAL_MIN_FRAMES:
            target = samples if idx < len(CALIBRATION_POINTS) else verify
            target.append((np.median(frames, axis=0), np.array([px * sw, py * sh])))
        else:
            log("calibration: skipped a dot (only %d good frames)" % len(frames))
    cv2.destroyWindow(win)
    if len(samples) < 8:
        raise RuntimeError("Not enough calibration points -- is your face visible to the camera?")
    coef = fit(samples)
    bias = np.zeros(2)
    if len(verify) >= 3:
        d = np.array([coef.predict(f) - t for f, t in verify])   # signed: + y means too LOW
        log("verification on %d fresh dots: mean error %.0f px, average offset x %+.0f y %+.0f px "
            "(positive y = cursor lands too low)"
            % (len(verify), np.mean(np.linalg.norm(d, axis=1)), d[:, 0].mean(), d[:, 1].mean()))
        bias = -np.median(d, axis=0)  # the fresh dots show where we are NOW; cancel that offset
    err = [np.linalg.norm(coef.predict(f) - t) for f, t in samples]
    log("calibration done: %d dots, mean error %.0f px, worst %.0f px"
        % (len(samples), np.mean(err), np.max(err)))
    coef.offset = bias
    if np.any(bias):
        resid = [np.linalg.norm(coef.predict(f) - t) for f, t in verify]
        log("applied drift correction x %+.0f y %+.0f px; the verification dots are now off by "
            "%.0f px on average" % (bias[0], bias[1], np.mean(resid)))
    # Personal blink threshold: a fraction of how open YOUR eyes are on average.
    open_ear = float(np.median(ears)) if ears else 0.3
    closed_thr = float(np.clip(CLOSED_FRACTION * open_ear, 0.08, BLINK_CLOSED_RATIO))
    log("eyes open ratio %.3f -> blink threshold %.3f" % (open_ear, closed_thr))
    return coef, closed_thr


def main():
    sw, sh = screen_size()
    cap = cv2.VideoCapture(0)
    # First launch: macOS shows a camera permission prompt that only stays up while
    # we're alive, so keep retrying for a minute to give you time to click Allow.
    for _ in range(30):
        if cap.isOpened():
            break
        log("Waiting for camera permission -- click Allow if macOS asks...")
        time.sleep(2)
        cap.release()
        cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Can't open the camera. Allow camera access for EyeCursor in "
                         "System Settings > Privacy & Security > Camera.")
    face = make_landmarker()
    pods = AirPods()
    check_accessibility()
    coef, closed_thr = calibrate(cap, face, sw, sh)
    smooth = OneEuro(SMOOTHING_MIN_CUTOFF, SMOOTHING_BETA)

    paused = False
    closed_since = None
    tilt_since = None
    tilt_dir = 0
    roll0 = None
    run_start = time.time()
    last_click = 0.0
    last_pos = np.array([sw / 2, sh / 2])
    log("Running. AirPods %s. Clench / long blink = click. Tilt head RIGHT 1.5s = quit, "
        "LEFT 1.5s = pause. Close eyes 3s = quit."
        % ("connected" if pods.ok else "not used"))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue
            now = time.time()
            h, w = frame.shape[:2]

            # --- head-tilt gestures (no pointing needed) ---
            if roll0 is None and pods.worn and now - run_start > 1.5:
                roll0 = pods.roll  # resting head position, taken just after calibration
                log("AirPods resting roll %.2f rad -- tilt is measured from here." % roll0)
            dr = 0.0 if roll0 is None else (pods.roll - roll0 + math.pi) % (2 * math.pi) - math.pi
            if roll0 is not None and pods.worn and abs(dr) > TILT_RAD:
                d = 1 if dr > 0 else -1
                if tilt_since is None or d != tilt_dir:
                    tilt_since, tilt_dir = now, d
                elif now - tilt_since >= TILT_HOLD_S:
                    if d > 0:
                        log("Head tilted right -- quitting.")
                        break
                    paused = not paused
                    announce_pause(paused)
                    tilt_since = now + 1.5  # require a re-tilt before it can toggle again
            else:
                tilt_since = None

            # --- jaw clench = click ---
            if pods.take_clench() and not paused and now - last_click > CLICK_COOLDOWN_S:
                do_click(last_pos, "clench")
                last_click = now

            lm, aux = detect(face, frame, time.monotonic())
            status = "no face"
            if lm:
                ear = min(eye_ratio(lm, L_EYE, w, h), eye_ratio(lm, R_EYE, w, h))
                # Prefer MediaPipe's blink scores: looking DOWN droops the eyelids, which the
                # eyelid-height ratio mistakes for a blink (false clicks, frozen cursor).
                blend = (aux or {}).get("blend")
                if blend:
                    eyes_closed = min(blend.get("eyeBlinkLeft", 0.0),
                                      blend.get("eyeBlinkRight", 0.0)) > BLINK_SCORE
                else:
                    eyes_closed = ear < closed_thr

                if eyes_closed:
                    # Freeze the cursor: closing eyes makes the iris landmark jump.
                    if closed_since is None:
                        closed_since = now
                    status = "closed %.2fs" % (now - closed_since)
                    if now - closed_since >= QUIT_CLOSED_S:
                        log("Eyes closed for %.0fs -- quitting." % QUIT_CLOSED_S)
                        break
                else:
                    if closed_since is not None:
                        dur = now - closed_since
                        if PAUSE_MIN_S <= dur < QUIT_CLOSED_S and now - run_start > EYE_PAUSE_GRACE_S:
                            paused = not paused
                            announce_pause(paused)
                        elif (not paused and CLICK_MIN_S <= dur <= CLICK_MAX_S
                              and now - last_click > CLICK_COOLDOWN_S):
                            do_click(last_pos, "long blink")
                            last_click = now
                            status = "CLICK"
                        closed_since = None
                    if not paused:
                        target = coef.predict(gaze_features(lm, w, h, aux))
                        target = np.clip(target, [0, 0], [sw - 1, sh - 1])
                        last_pos = smooth(target, now)
                        move_cursor(float(last_pos[0]), float(last_pos[1]))
                        if status != "CLICK":
                            status = "tracking"
            if paused:
                status = "PAUSED"

            if PREVIEW:
                small = cv2.resize(frame, (320, 180))
                cv2.putText(small, status, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (0, 165, 255) if paused else (0, 255, 0), 1)
                cv2.imshow(PREVIEW_WIN, small)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("p"):
                    paused = not paused
                if k == ord("c"):
                    coef, closed_thr = calibrate(cap, face, sw, sh)
                    smooth = OneEuro(SMOOTHING_MIN_CUTOFF, SMOOTHING_BETA)
    except KeyboardInterrupt:
        pass
    finally:
        pods.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
