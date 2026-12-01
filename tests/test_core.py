import importlib.util
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

HAS_PYQT6 = importlib.util.find_spec("PyQt6") is not None
HAS_MEDIAPIPE = importlib.util.find_spec("mediapipe") is not None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from constants import Message, POST, TEXT, VIDEO, FILE  # noqa: E402


class TestMessageSerialization(unittest.TestCase):
    def test_text_round_trip(self):
        msg = Message("alice", POST, TEXT, "hello world", ("bob", "carol"))
        restored = Message.deserialize(msg.serialize())
        self.assertEqual(msg, restored)

    def test_bytes_round_trip(self):
        msg = Message("alice", POST, FILE, b"\x00\x01\x02\xff", ("bob",))
        restored = Message.deserialize(msg.serialize())
        self.assertEqual(msg, restored)

    def test_ndarray_round_trip(self):
        arr = np.array([10, 20, 30, 255], dtype=np.uint8)
        msg = Message("alice", POST, VIDEO, arr)
        restored = Message.deserialize(msg.serialize())
        self.assertEqual(restored.from_name, "alice")
        self.assertEqual(restored.data_type, VIDEO)
        self.assertTrue(np.array_equal(arr, restored.data))

    def test_invalid_frame_rejected(self):
        with self.assertRaises(ValueError):
            Message.deserialize(b"bad")


class TestFileTransferSanitization(unittest.TestCase):
    @unittest.skipUnless(HAS_PYQT6, "PyQt6 not installed")
    def test_path_traversal_sanitized_into_downloads(self):
        from client import ServerConnection

        with tempfile.TemporaryDirectory() as tmpdir:
            conn = ServerConnection.__new__(ServerConnection)
            conn.name = "bob"
            conn.receiving_files = {}
            conn.downloads_dir = os.path.join(tmpdir, "downloads")
            emitted = []
            conn.add_msg_signal = SimpleNamespace(emit=lambda s, m: emitted.append((s, m)))

            conn.handle_file_message(Message("alice", POST, FILE, "../../evil.txt"), "alice")
            conn.handle_file_message(Message("alice", POST, FILE, b"payload"), "alice")
            conn.handle_file_message(Message("alice", POST, FILE, None), "alice")

            expected = os.path.join(conn.downloads_dir, "evil.txt")
            self.assertTrue(os.path.exists(expected))
            with open(expected, "rb") as f:
                self.assertEqual(f.read(), b"payload")
            self.assertEqual(len(emitted), 1)


class TestGestureDetection(unittest.TestCase):
    @staticmethod
    def _make_hand_landmarks(extended_map):
        import mediapipe as mp

        pts = {i: (0.5, 0.8) for i in range(21)}
        lm = mp.solutions.hands.HandLandmark
        pts[lm.WRIST] = (0.5, 0.9)
        pts[lm.THUMB_CMC] = (0.45, 0.8)
        pts[lm.INDEX_FINGER_MCP] = (0.47, 0.65)
        pts[lm.MIDDLE_FINGER_MCP] = (0.50, 0.65)
        pts[lm.RING_FINGER_MCP] = (0.53, 0.65)
        pts[lm.PINKY_MCP] = (0.56, 0.65)

        pts[lm.THUMB_TIP] = (0.25, 0.7) if extended_map.get("thumb") else (0.46, 0.78)
        pts[lm.INDEX_FINGER_TIP] = (0.47, 0.35) if extended_map.get("index") else (0.47, 0.72)
        pts[lm.MIDDLE_FINGER_TIP] = (0.50, 0.35) if extended_map.get("middle") else (0.50, 0.72)
        pts[lm.RING_FINGER_TIP] = (0.53, 0.35) if extended_map.get("ring") else (0.53, 0.72)
        pts[lm.PINKY_TIP] = (0.56, 0.35) if extended_map.get("pinky") else (0.56, 0.72)

        landmarks = [SimpleNamespace(x=pts[i][0], y=pts[i][1]) for i in range(21)]
        return SimpleNamespace(landmark=landmarks)

    @unittest.skipUnless(HAS_MEDIAPIPE and HAS_PYQT6, "mediapipe/PyQt6 not installed")
    def test_detect_gestures(self):
        import mediapipe as mp
        from gesture_control import AdvancedGestureController

        ctrl = AdvancedGestureController.__new__(AdvancedGestureController)
        ctrl.mp_hands = mp.solutions.hands

        self.assertEqual(
            ctrl.detect_gesture(self._make_hand_landmarks({"index": True})),
            "pointing_up",
        )
        self.assertEqual(
            ctrl.detect_gesture(self._make_hand_landmarks({"index": True, "middle": True})),
            "peace_sign",
        )
        self.assertEqual(
            ctrl.detect_gesture(self._make_hand_landmarks({"thumb": True})),
            "thumbs_up",
        )
        self.assertEqual(
            ctrl.detect_gesture(self._make_hand_landmarks({})),
            "fist",
        )
        self.assertEqual(
            ctrl.detect_gesture(
                self._make_hand_landmarks(
                    {"thumb": True, "index": True, "middle": True, "ring": True, "pinky": True}
                )
            ),
            "open_palm",
        )


if __name__ == "__main__":
    unittest.main()
