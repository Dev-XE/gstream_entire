#!/usr/bin/env python3
"""
ROS2 Node: Combined ArUco + AprilTag + QR Code Detector

Subscribes:
  /camera/image_raw  (sensor_msgs/Image)

Publishes:
  /marker_detector/image_annotated  (sensor_msgs/Image)
  /marker_detector/detections        (marker_detector_msgs/MarkerDetectionArray)  [custom]
  /marker_detector/aruco             (std_msgs/String)  — JSON list
  /marker_detector/apriltag          (std_msgs/String)  — JSON list
  /marker_detector/qr                (std_msgs/String)  — JSON list

Parameters:
  camera_index       (int,    default 0)      — webcam index (used only in standalone mode)
  use_camera_topic   (bool,   default True)   — subscribe to /camera/image_raw instead of opening webcam
  aruco_dict         (string, default "4X4_1000")
  apriltag_family    (string, default "tag36h11")
  show_window        (bool,   default False)
  image_width        (int,    default 1280)
  image_height       (int,    default 720)
"""

import json
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy

import cv2
import cv2.aruco as aruco
import numpy as np

from sensor_msgs.msg import Image
from std_msgs.msg import String
from cv_bridge import CvBridge

# Optional dependencies — graceful fallback if not installed
try:
    from pupil_apriltags import Detector as AprilTagDetector
    APRILTAG_AVAILABLE = True
except ImportError:
    APRILTAG_AVAILABLE = False

try:
    from pyzbar.pyzbar import decode as qr_decode
    PYZBAR_AVAILABLE = True
except ImportError:
    PYZBAR_AVAILABLE = False


# ---------- Helpers ----------

ARUCO_DICT_MAP = {
    "4X4_50":    aruco.DICT_4X4_50,
    "4X4_100":   aruco.DICT_4X4_100,
    "4X4_250":   aruco.DICT_4X4_250,
    "4X4_1000":  aruco.DICT_4X4_1000,
    "5X5_50":    aruco.DICT_5X5_50,
    "5X5_100":   aruco.DICT_5X5_100,
    "5X5_250":   aruco.DICT_5X5_250,
    "5X5_1000":  aruco.DICT_5X5_1000,
    "6X6_50":    aruco.DICT_6X6_50,
    "6X6_250":   aruco.DICT_6X6_250,
    "6X6_1000":  aruco.DICT_6X6_1000,
}


class MarkerDetectorNode(Node):
    def __init__(self):
        super().__init__("marker_detector_node")

        # ---- Declare parameters ----
        self.declare_parameter("camera_index",     0)
        self.declare_parameter("use_camera_topic", True)
        self.declare_parameter("aruco_dict",       "4X4_1000")
        self.declare_parameter("apriltag_family",  "tag36h11")
        self.declare_parameter("show_window",      False)
        self.declare_parameter("image_width",      1280)
        self.declare_parameter("image_height",     720)

        self.camera_index     = self.get_parameter("camera_index").value
        self.use_camera_topic = self.get_parameter("use_camera_topic").value
        self.aruco_dict_name  = self.get_parameter("aruco_dict").value
        self.apriltag_family  = self.get_parameter("apriltag_family").value
        self.show_window      = self.get_parameter("show_window").value
        self.image_width      = self.get_parameter("image_width").value
        self.image_height     = self.get_parameter("image_height").value

        self.bridge = CvBridge()

        # ---- ArUco setup ----
        dict_id = ARUCO_DICT_MAP.get(self.aruco_dict_name, aruco.DICT_4X4_1000)
        aruco_dictionary = aruco.getPredefinedDictionary(dict_id)
        aruco_params     = aruco.DetectorParameters()
        self.aruco_detector = aruco.ArucoDetector(aruco_dictionary, aruco_params)
        self.get_logger().info(f"ArUco detector initialised (dict={self.aruco_dict_name})")

        # ---- AprilTag setup ----
        if APRILTAG_AVAILABLE:
            self.apriltag_detector = AprilTagDetector(
                families=self.apriltag_family,
                nthreads=2,
                quad_decimate=1.0,
                quad_sigma=0.0,
                refine_edges=1,
                decode_sharpening=0.25,
                debug=0,
            )
            self.get_logger().info(f"AprilTag detector initialised (family={self.apriltag_family})")
        else:
            self.apriltag_detector = None
            self.get_logger().warn("pupil_apriltags not installed — AprilTag detection disabled")

        # ---- QR setup ----
        if PYZBAR_AVAILABLE:
            self.get_logger().info("pyzbar QR decoder available")
        else:
            self.get_logger().warn("pyzbar not installed — QR detection disabled")

        # ---- Publishers ----
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.pub_image   = self.create_publisher(Image,  "/marker_detector/image_annotated", qos)
        self.pub_aruco   = self.create_publisher(String, "/marker_detector/aruco",            10)
        self.pub_april   = self.create_publisher(String, "/marker_detector/apriltag",         10)
        self.pub_qr      = self.create_publisher(String, "/marker_detector/qr",               10)

        # ---- Input source ----
        if self.use_camera_topic:
            self.cap = None
            self.sub_image = self.create_subscription(
                Image,
                "/camera/image_raw",
                self._image_callback,
                qos,
            )
            self.get_logger().info("Subscribed to /camera/image_raw")
        else:
            self.sub_image = None
            self.cap = cv2.VideoCapture(self.camera_index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.image_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.image_height)
            if not self.cap.isOpened():
                self.get_logger().error(f"Cannot open camera index {self.camera_index}")
                raise RuntimeError("Camera open failed")
            # Timer drives frame grabbing at ~30 Hz
            self.create_timer(1.0 / 30.0, self._timer_callback)
            self.get_logger().info(f"Opening webcam index {self.camera_index}")

        self.get_logger().info("MarkerDetectorNode ready")

    # ------------------------------------------------------------------
    # Frame processing — shared by both input modes
    # ------------------------------------------------------------------
    def _process_frame(self, frame):
        """Detect all markers, annotate frame, publish results."""
        aruco_results   = []
        apriltag_results = []
        qr_results      = []

        # ---- QR Codes ----
        if PYZBAR_AVAILABLE:
            qr_codes = qr_decode(frame)
            for qr in qr_codes:
                text = qr.data.decode("utf-8")
                qr_results.append({"data": text, "rect": list(qr.rect)})
                self.get_logger().info(f"QR: {text}")

                pts = qr.polygon
                for i in range(len(pts)):
                    cv2.line(frame, pts[i], pts[(i + 1) % len(pts)], (0, 255, 0), 2)
                cv2.putText(
                    frame, text,
                    (qr.rect.left, qr.rect.top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2,
                )

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # ---- AprilTags ----
        if self.apriltag_detector is not None:
            tags = self.apriltag_detector.detect(gray)
            for tag in tags:
                tag_id  = tag.tag_id
                corners = tag.corners.astype(int)
                center  = (int(tag.center[0]), int(tag.center[1]))
                apriltag_results.append({"id": tag_id, "center": list(tag.center.tolist()),
                                          "corners": corners.tolist()})
                self.get_logger().info(f"AprilTag ID: {tag_id}")

                for i in range(4):
                    cv2.line(frame, tuple(corners[i]), tuple(corners[(i + 1) % 4]), (255, 0, 0), 2)
                cv2.circle(frame, center, 5, (0, 0, 255), -1)
                cv2.putText(
                    frame, f"APRIL {tag_id}",
                    (center[0] - 20, center[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2,
                )

        # ---- ArUco ----
        corners, ids, _ = self.aruco_detector.detectMarkers(gray)
        if ids is not None:
            aruco.drawDetectedMarkers(frame, corners, ids)
            for i, marker_id in enumerate(ids.flatten()):
                c = corners[i][0]
                cx = int(c[:, 0].mean())
                cy = int(c[:, 1].mean())
                aruco_results.append({"id": int(marker_id),
                                       "center": [cx, cy],
                                       "corners": c.tolist()})
                self.get_logger().info(f"ArUco ID: {marker_id}")
                cv2.putText(
                    frame, f"ARUCO {marker_id}",
                    (cx - 20, cy - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )

        # ---- Publish ----
        now = self.get_clock().now().to_msg()

        img_msg = self.bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        img_msg.header.stamp = now
        img_msg.header.frame_id = "camera_frame"
        self.pub_image.publish(img_msg)

        self.pub_aruco.publish(String(data=json.dumps(aruco_results)))
        self.pub_april.publish(String(data=json.dumps(apriltag_results)))
        self.pub_qr.publish(String(data=json.dumps(qr_results)))

        # ---- Optional window ----
        if self.show_window:
            cv2.imshow("MarkerDetector — ROS2", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                rclpy.shutdown()

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    def _image_callback(self, msg: Image):
        """Called when a new image arrives on /camera/image_raw."""
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.get_logger().error(f"cv_bridge conversion failed: {e}")
            return
        self._process_frame(frame)

    def _timer_callback(self):
        """Called at ~30 Hz when using direct webcam capture."""
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warn("Failed to grab frame from webcam")
            return
        self._process_frame(frame)

    # ------------------------------------------------------------------
    def destroy_node(self):
        if self.cap is not None:
            self.cap.release()
        if self.show_window:
            cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MarkerDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
