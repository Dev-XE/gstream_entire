#!/usr/bin/env python3
"""
detector.py  -  Run on LAPTOP only  (no ROS2 required)
========================================================
Receives the H.264 stream from the Jetson on PORT_DETECT,
decodes it via GStreamer into OpenCV frames, and runs:
    QR Code detection       (pyzbar)          -- green overlay
    AprilTag detection      (pupil_apriltags)  -- blue overlay
    ArUco marker detection  (cv2.aruco)        -- red overlay

Opens its own window: "ROV Detector"
Run alongside receiver.py for two independent windows.

HOW TO RUN (on laptop, in a second terminal):
    python3 detector.py

HOW TO STOP:
    Press  q  in the detector window, or Ctrl+C in the terminal.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  EDIT ONLY THE BLOCK BELOW — NOTHING ELSE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

# Must match PORT_DETECT in transmitter.py.
PORT_DETECT = 5001

# Jitter buffer in milliseconds. 10 ms is fine on direct Ethernet.
LATENCY_MS  = 10

# Run detectors every N frames.
#   1 = every frame  (highest CPU on laptop)
#   2 = every other  (good balance)
#   3 = every third  (low CPU, slightly less responsive detection)
# Start at 2. Raise if your laptop fan spins up.
DETECT_EVERY_N_FRAMES = 2

# AprilTag family. Must match the physical tags used underwater.
# Common options: "tag36h11", "tag25h9", "tag16h5"
APRILTAG_FAMILY = "tag36h11"

# ArUco dictionary. Must match what was used to print the markers.
# Common options: DICT_4X4_50, DICT_4X4_250, DICT_4X4_1000,
#                 DICT_5X5_100, DICT_6X6_250, DICT_ARUCO_ORIGINAL
ARUCO_DICT_NAME = "DICT_4X4_1000"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#   DO NOT EDIT ANYTHING BELOW THIS LINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

import sys
import signal
import time
import numpy as np
import cv2
import cv2.aruco as aruco

# ── Optional dependency: pupil_apriltags ──────────────────────────────────────
try:
    from pupil_apriltags import Detector as AprilDetector
    _APRIL_AVAILABLE = True
except ImportError:
    print("[WARN] pupil_apriltags not installed. AprilTag detection disabled.")
    print("       Install: pip install pupil-apriltags")
    AprilDetector    = None
    _APRIL_AVAILABLE = False

# ── Optional dependency: pyzbar ───────────────────────────────────────────────
try:
    from pyzbar.pyzbar import decode as qr_decode
    _QR_AVAILABLE = True
except ImportError:
    print("[WARN] pyzbar not installed. QR code detection disabled.")
    print("       Install: pip install pyzbar  &&  sudo apt install libzbar0")
    qr_decode    = None
    _QR_AVAILABLE = False

# ── GStreamer ──────────────────────────────────────────────────────────────────
try:
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    Gst.init(None)
except Exception as e:
    print(f"[ERROR] GStreamer Python bindings not found: {e}")
    print("        Fix: sudo apt install python3-gi gir1.2-gstreamer-1.0")
    sys.exit(1)


# ── GStreamer → OpenCV pipeline ────────────────────────────────────────────────
#
# This pipeline receives the UDP stream, decodes H.264, and delivers raw BGR
# frames directly into OpenCV via appsink. No display window is opened by
# GStreamer — OpenCV's imshow() handles the window.
#
# appsink settings:
#   emit-signals=true   : trigger a Python callback on each new frame.
#   max-buffers=1       : hold at most 1 frame in the sink queue.
#   drop=true           : if OpenCV is busy detecting, drop the oldest frame
#                         rather than backing up. This prevents the pipeline
#                         from stalling due to slow detection.
#   sync=false          : do not wait for a clock — deliver frames immediately.

GST_PIPELINE = (
    f"udpsrc port={PORT_DETECT} "
    f"caps=\"application/x-rtp, media=video, encoding-name=H264, payload=96\" ! "
    f"rtpjitterbuffer latency={LATENCY_MS} ! "
    f"rtph264depay ! "
    f"h264parse ! "
    f"avdec_h264 ! "
    f"videoconvert ! "
    f"video/x-raw,format=BGR ! "
    f"appsink name=sink emit-signals=true max-buffers=1 drop=true sync=false"
)


# ── Detector initialisation ───────────────────────────────────────────────────

def build_apriltag_detector():
    """
    Build the AprilTag detector with CPU-friendly settings.
    quad_decimate=2.0 halves the internal image resolution before processing.
    This roughly halves CPU cost with minimal detection accuracy loss at
    the distances typical for an ROV mission.
    """
    if not _APRIL_AVAILABLE:
        return None
    return AprilDetector(
        families        = APRILTAG_FAMILY,
        nthreads        = 2,      # 2 threads — sufficient, won't monopolise CPU
        quad_decimate   = 2.0,    # downsample internally for speed (was 1.0)
        quad_sigma      = 0.0,
        refine_edges    = 1,
        decode_sharpening = 0.25,
        debug           = 0,
    )


def build_aruco_detector():
    """
    Build the ArUco detector.
    Uses relaxed perimeter rates to reduce false positive checks,
    which lowers wasted CPU on busy underwater backgrounds.
    """
    d = aruco.getPredefinedDictionary(getattr(aruco, ARUCO_DICT_NAME))
    p = aruco.DetectorParameters()
    p.minMarkerPerimeterRate = 0.03
    p.maxMarkerPerimeterRate = 4.0
    return aruco.ArucoDetector(d, p)


# ── Per-frame annotation functions ────────────────────────────────────────────

def annotate_qr(frame):
    """
    Detect QR codes and draw green outlines + decoded text on the frame.
    Modifies frame in-place.
    """
    if not _QR_AVAILABLE:
        return
    try:
        for qr in qr_decode(frame):
            text = qr.data.decode("utf-8", errors="replace")
            print(f"[QR]      {text}", flush=True)

            pts = qr.polygon
            for i in range(len(pts)):
                cv2.line(frame, pts[i], pts[(i + 1) % len(pts)], (0, 255, 0), 2)

            label_y = max(qr.rect.top - 10, 15)   # prevent text going off-screen top
            cv2.putText(frame, text, (qr.rect.left, label_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    except Exception as e:
        # Never let a detection error crash the main loop.
        print(f"[WARN] QR detection error: {e}", flush=True)


def annotate_apriltag(frame, gray, detector):
    """
    Detect AprilTags and draw blue outlines + ID labels on the frame.
    Modifies frame in-place.
    """
    if detector is None:
        return
    try:
        for tag in detector.detect(gray):
            print(f"[APRIL]   ID={tag.tag_id}", flush=True)

            corners = tag.corners.astype(int)
            for i in range(4):
                cv2.line(frame,
                         tuple(corners[i]),
                         tuple(corners[(i + 1) % 4]),
                         (255, 100, 0), 2)

            cx = int(tag.center[0])
            cy = int(tag.center[1])
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"APRIL {tag.tag_id}",
                        (cx - 30, max(cy - 12, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 100, 0), 2)
    except Exception as e:
        print(f"[WARN] AprilTag detection error: {e}", flush=True)


def annotate_aruco(frame, gray, detector):
    """
    Detect ArUco markers and draw red outlines + ID labels on the frame.
    Modifies frame in-place.
    """
    try:
        corners, ids, _ = detector.detectMarkers(gray)
        if ids is None:
            return

        aruco.drawDetectedMarkers(frame, corners, ids)

        for i, aruco_id in enumerate(ids.flatten()):
            print(f"[ARUCO]   ID={aruco_id}", flush=True)

            c  = corners[i][0]
            cx = int(c[:, 0].mean())
            cy = int(c[:, 1].mean())
            cv2.putText(frame, f"ARUCO {aruco_id}",
                        (cx - 30, max(cy - 20, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
    except Exception as e:
        print(f"[WARN] ArUco detection error: {e}", flush=True)


# ── Main loop ──────────────────────────────────────────────────────────────────

def main():
    print(f"\n[Detector] ── Starting ────────────────────────────────")
    print(f"[Detector]  UDP port     : {PORT_DETECT}")
    print(f"[Detector]  Jitter buf   : {LATENCY_MS} ms")
    print(f"[Detector]  Detect every : {DETECT_EVERY_N_FRAMES} frame(s)")
    print(f"[Detector]  QR           : {'ON' if _QR_AVAILABLE    else 'OFF (pyzbar missing)'}")
    print(f"[Detector]  AprilTag     : {'ON' if _APRIL_AVAILABLE  else 'OFF (pupil_apriltags missing)'}")
    print(f"[Detector]  ArUco        : ON  ({ARUCO_DICT_NAME})")
    print(f"[Detector] ── Waiting for stream from Jetson... ────────")
    print(f"[Detector]  Make sure transmitter.py is running first.")
    print(f"[Detector]  Press  q  in the window or Ctrl+C to stop.\n")

    # Open the GStreamer pipeline as a VideoCapture source.
    # CAP_GSTREAMER tells OpenCV to use GStreamer backend (not V4L2).
    cap = cv2.VideoCapture(GST_PIPELINE, cv2.CAP_GSTREAMER)

    if not cap.isOpened():
        print("[Detector] ERROR: Could not open GStreamer pipeline.")
        print("           Is transmitter.py running on the Jetson?")
        print("           Is the Ethernet cable connected?")
        print("           Is the port correct?")
        sys.exit(1)

    print("[Detector] Stream opened successfully.")

    # Build detectors.
    april_det = build_apriltag_detector()
    aruco_det = build_aruco_detector()

    frame_count   = 0
    missed_frames = 0
    MAX_MISSED    = 30   # after 30 consecutive missed frames, warn the user

    # Graceful shutdown on Ctrl+C or SIGTERM.
    _running = [True]
    def _sig_handler(sig, frame_):
        print("\n[Detector] Shutdown signal received. Stopping...")
        _running[0] = False
    signal.signal(signal.SIGINT,  _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    while _running[0]:
        ret, frame = cap.read()

        if not ret or frame is None:
            missed_frames += 1
            if missed_frames == 1:
                print("[Detector] Frame grab failed — waiting for stream...", flush=True)
            if missed_frames >= MAX_MISSED:
                print(f"[Detector] WARNING: {MAX_MISSED} consecutive frames missed. "
                      f"Is the Jetson still streaming?", flush=True)
                missed_frames = 0   # reset counter so it doesn't spam
            cv2.waitKey(50)
            continue

        # Reset missed frame counter on a successful read.
        missed_frames = 0
        frame_count  += 1

        # Run detectors every N frames to keep laptop CPU manageable.
        if frame_count % DETECT_EVERY_N_FRAMES == 0:
            # Convert to grayscale once — shared by both AprilTag and ArUco.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            annotate_qr(frame)
            annotate_apriltag(frame, gray, april_det)
            annotate_aruco(frame, gray, aruco_det)

        # Heads-up display overlay.
        cv2.putText(frame,
                    f"ROV Detector | ArUco + AprilTag + QR | frame {frame_count}",
                    (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("ROV Detector", frame)

        # waitKey(1) gives OpenCV time to render the window.
        # 0xFF mask is required on some 64-bit platforms.
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[Detector] 'q' pressed. Stopping.")
            break

    # ── Cleanup ───────────────────────────────────────────────────────────────
    print("[Detector] Releasing capture...")
    cap.release()
    cv2.destroyAllWindows()
    print("[Detector] Stopped cleanly.")


if __name__ == "__main__":
    main()
