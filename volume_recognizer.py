import ctypes
import math
import platform
import time
from ctypes import wintypes
from pathlib import Path
from types import SimpleNamespace

import cv2
import mediapipe as mp

MIN_DETECTION_CONFIDENCE = 0.55
MIN_TRACKING_CONFIDENCE = 0.55
DEFAULT_CLOSED_GAP_RATIO = 0.15
DEFAULT_OPEN_GAP_RATIO = 1.40
MIN_CALIBRATION_SPAN = 0.12
SMOOTHING_TIME_SECONDS = 0.18
MAX_VOLUME_CHANGE_PER_SECOND = 0.25


def gap_to_volume_percent(gap_ratio, closed_gap_ratio, open_gap_ratio):
    if open_gap_ratio <= closed_gap_ratio:
        raise ValueError("The open-gap calibration must exceed the closed-gap calibration")
    normalized_gap = max(
        0.0,
        min(
            1.0,
            (gap_ratio - closed_gap_ratio) / (open_gap_ratio - closed_gap_ratio),
        ),
    )
    eased_gap = normalized_gap * normalized_gap * (3 - 2 * normalized_gap)
    return eased_gap * 100


def move_volume_toward(current, target, elapsed):
    max_change = MAX_VOLUME_CHANGE_PER_SECOND * max(elapsed, 0.0)
    difference = max(-max_change, min(max_change, target - current))
    return max(0.0, min(1.0, current + difference))


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", wintypes.BYTE * 8),
    ]


def parse_guid(value):
    result = GUID()
    status = ctypes.windll.ole32.CLSIDFromString(value, ctypes.byref(result))
    if status < 0:
        raise OSError("Could not parse Windows audio interface GUID")
    return result


def com_method(interface, index, result_type, *argument_types):
    table = ctypes.cast(
        interface,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
    ).contents
    return ctypes.WINFUNCTYPE(
        result_type,
        ctypes.c_void_p,
        *argument_types,
    )(table[index])


def check_hresult(status, operation):
    if status < 0:
        raise OSError(
            "{} failed with HRESULT 0x{:08X}".format(
                operation,
                status & 0xFFFFFFFF,
            )
        )


class WindowsMasterVolume:
    def __init__(self):
        if platform.system() != "Windows":
            raise RuntimeError("Direct master-volume control requires Windows")

        self.ole32 = ctypes.OleDLL("ole32")
        self.ole32.CoInitialize.argtypes = [ctypes.c_void_p]
        self.ole32.CoInitialize.restype = ctypes.c_long
        self.ole32.CoCreateInstance.argtypes = [
            ctypes.POINTER(GUID),
            ctypes.c_void_p,
            wintypes.DWORD,
            ctypes.POINTER(GUID),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.ole32.CoCreateInstance.restype = ctypes.c_long
        self.initialized = False
        self.enumerator = ctypes.c_void_p()
        self.device = ctypes.c_void_p()
        self.endpoint = ctypes.c_void_p()

        try:
            check_hresult(self.ole32.CoInitialize(None), "CoInitialize")
            self.initialized = True
            check_hresult(
                self.ole32.CoCreateInstance(
                    ctypes.byref(
                        parse_guid("{BCDE0395-E52F-467C-8E3D-C4579291692E}")
                    ),
                    None,
                    1,
                    ctypes.byref(
                        parse_guid("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
                    ),
                    ctypes.byref(self.enumerator),
                ),
                "Create audio device enumerator",
            )
            check_hresult(
                com_method(
                    self.enumerator,
                    4,
                    ctypes.c_long,
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_void_p),
                )(self.enumerator, 0, 1, ctypes.byref(self.device)),
                "Get default audio output",
            )
            endpoint_iid = parse_guid("{5CDF2C82-841E-4546-9722-0CF74078229A}")
            check_hresult(
                com_method(
                    self.device,
                    3,
                    ctypes.c_long,
                    ctypes.POINTER(GUID),
                    wintypes.DWORD,
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_void_p),
                )(
                    self.device,
                    ctypes.byref(endpoint_iid),
                    1,
                    None,
                    ctypes.byref(self.endpoint),
                ),
                "Activate master-volume control",
            )
        except Exception:
            self.close()
            raise

    def get_volume(self):
        level = ctypes.c_float()
        check_hresult(
            com_method(
                self.endpoint,
                9,
                ctypes.c_long,
                ctypes.POINTER(ctypes.c_float),
            )(self.endpoint, ctypes.byref(level)),
            "Read master volume",
        )
        return max(0.0, min(1.0, level.value))

    def set_volume(self, level):
        level = max(0.0, min(1.0, level))
        check_hresult(
            com_method(
                self.endpoint,
                7,
                ctypes.c_long,
                ctypes.c_float,
                ctypes.c_void_p,
            )(self.endpoint, ctypes.c_float(level), None),
            "Set master volume",
        )

    def close(self):
        for attribute in ("endpoint", "device", "enumerator"):
            interface = getattr(self, attribute, None)
            if interface and interface.value:
                com_method(interface, 2, ctypes.c_ulong)(interface)
                setattr(self, attribute, ctypes.c_void_p())
        if getattr(self, "initialized", False):
            self.ole32.CoUninitialize()
            self.initialized = False


if not hasattr(mp, "solutions"):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = Path(__file__).with_name("hand_landmarker.task")
    if not model_path.is_file():
        raise RuntimeError(
            "Missing hand_landmarker.task. Download it beside this script "
            "from Google's MediaPipe model repository."
        )

    class LegacyHand:
        def __init__(self, landmarks):
            self.landmark = list(landmarks)

    class TasksHands:
        def __init__(
            self,
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        ):
            self.running_mode = (
                vision.RunningMode.IMAGE
                if static_image_mode
                else vision.RunningMode.VIDEO
            )
            options = vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
                running_mode=self.running_mode,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)
            self.timestamp_ms = 0

        def process(self, rgb_image):
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
            if self.running_mode == vision.RunningMode.IMAGE:
                result = self.landmarker.detect(mp_image)
                hands = [LegacyHand(hand) for hand in result.hand_landmarks]
                return SimpleNamespace(multihand_landmarks=hands)
            self.timestamp_ms += 1
            result = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)
            hands = [LegacyHand(hand) for hand in result.hand_landmarks]
            return SimpleNamespace(multihand_landmarks=hands)

        def close(self):
            self.landmarker.close()

    def draw_landmarks(image, hand):
        height, width = image.shape[:2]
        points = [
            (int(landmark.x * width), int(landmark.y * height))
            for landmark in hand.landmark
        ]
        for connection in vision.HandLandmarksConnections.HAND_CONNECTIONS:
            cv2.line(
                image,
                points[connection.start],
                points[connection.end],
                (255, 255, 255),
                2,
            )

    mp.solutions = SimpleNamespace(
        drawing_utils=SimpleNamespace(draw_landmarks=draw_landmarks),
        hands=SimpleNamespace(Hands=TasksHands),
    )

drawing_utils = mp.solutions.drawing_utils
hands_classifier = None
audio = None
capture = None
fps = 0.0
smoothed_volume_percent = None
closed_gap_ratio = DEFAULT_CLOSED_GAP_RATIO
open_gap_ratio = DEFAULT_OPEN_GAP_RATIO
calibration_message = "C = closed fingers | O = fully open fingers"
last_frame_started = None
try:
    hands_classifier = mp.solutions.hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    audio = WindowsMasterVolume()
    capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        raise RuntimeError("Could not open the camera")

    actual_volume = audio.get_volume()
    while True:
        frame_started = time.perf_counter()
        frame_delta = (
            1.0 / 30.0
            if last_frame_started is None
            else max(frame_started - last_frame_started, 0.0)
        )
        last_frame_started = frame_started
        success, image = capture.read()
        if not success:
            break
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = hands_classifier.process(rgb_image)
        hands = results.multihand_landmarks
        gap_ratio = None
        if hands:
            for hand in hands:
                drawing_utils.draw_landmarks(image, hand)
                landmarks = hand.landmark
                for landmark_id, landmark in enumerate(landmarks):
                    x = int(landmark.x * image.shape[1])
                    y = int(landmark.y * image.shape[0])
                    if landmark_id == 8:
                        index_tip = (x, y)
                        cv2.circle(image, index_tip, 10, (0, 255, 0), cv2.FILLED)
                    elif landmark_id == 4:
                        thumb_tip = (x, y)
                        cv2.circle(image, thumb_tip, 10, (0, 0, 255), cv2.FILLED)

                if len(landmarks) > 17:
                    index_base = (
                        int(landmarks[5].x * image.shape[1]),
                        int(landmarks[5].y * image.shape[0]),
                    )
                    pinky_base = (
                        int(landmarks[17].x * image.shape[1]),
                        int(landmarks[17].y * image.shape[0]),
                    )
                    palm_width = max(
                        ((index_base[0] - pinky_base[0]) ** 2
                         + (index_base[1] - pinky_base[1]) ** 2) ** 0.5,
                        1.0,
                    )
                    finger_gap = (
                        ((thumb_tip[0] - index_tip[0]) ** 2
                         + (thumb_tip[1] - index_tip[1]) ** 2) ** 0.5
                    )
                    gap_ratio = finger_gap / palm_width
                    raw_percent = gap_to_volume_percent(
                        gap_ratio,
                        closed_gap_ratio,
                        open_gap_ratio,
                    )
                    if smoothed_volume_percent is None:
                        smoothed_volume_percent = raw_percent
                    else:
                        smoothing_alpha = 1 - math.exp(
                            -frame_delta / SMOOTHING_TIME_SECONDS
                        )
                        smoothed_volume_percent += smoothing_alpha * (
                            raw_percent - smoothed_volume_percent
                        )
                        if raw_percent == 0.0 and smoothed_volume_percent < 0.5:
                            smoothed_volume_percent = 0.0

                    cv2.line(image, thumb_tip, index_tip, (0, 255, 0), 3)

        actual_volume = audio.get_volume()
        if gap_ratio is not None and smoothed_volume_percent is not None:
            target_volume = smoothed_volume_percent / 100
            next_volume = move_volume_toward(
                actual_volume,
                target_volume,
                frame_delta,
            )
            if abs(next_volume - actual_volume) > 0.001:
                audio.set_volume(next_volume)
                actual_volume = audio.get_volume()

        elapsed = max(time.perf_counter() - frame_started, 0.001)
        measured_fps = 1.0 / elapsed
        fps = measured_fps if fps == 0.0 else 0.8 * fps + 0.2 * measured_fps

        panel = image.copy()
        cv2.rectangle(panel, (16, 16), (456, 225), (24, 31, 42), cv2.FILLED)
        cv2.addWeighted(panel, 0.82, image, 0.18, 0, image)
        cv2.putText(
            image, "HAND VOLUME CONTROL", (32, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (245, 248, 255), 2,
        )
        target_label = (
            "{}%".format(int(round(smoothed_volume_percent)))
            if smoothed_volume_percent is not None
            else "--"
        )
        cv2.putText(
            image,
            "SYSTEM {:d}%   TARGET {}".format(
                int(round(actual_volume * 100)),
                target_label,
            ),
            (32, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (220, 230, 240),
            2,
        )
        bar_left, bar_top = 32, 94
        bar_width, bar_height = 408, 30
        cv2.rectangle(
            image,
            (bar_left, bar_top),
            (bar_left + bar_width, bar_top + bar_height),
            (190, 205, 220),
            1,
        )
        fill_width = int((bar_width - 4) * actual_volume)
        if fill_width:
            cv2.rectangle(
                image,
                (bar_left + 2, bar_top + 2),
                (bar_left + 2 + fill_width, bar_top + bar_height - 2),
                (70, 190, 120),
                cv2.FILLED,
            )
        if smoothed_volume_percent is not None:
            target_x = bar_left + 2 + int(
                (bar_width - 4) * smoothed_volume_percent / 100
            )
            cv2.line(
                image,
                (target_x, bar_top - 3),
                (target_x, bar_top + bar_height + 3),
                (255, 220, 90),
                2,
            )
        cv2.putText(
            image,
            "GAP: {}".format(
                "{:.2f}x palm".format(gap_ratio) if gap_ratio is not None else "--"
            ),
            (32, 153),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (210, 220, 232),
            1,
        )
        cv2.putText(
            image,
            calibration_message,
            (32, 181),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (145, 205, 255),
            1,
        )
        cv2.putText(
            image,
            "FPS {:.1f}   |   C closed   O fully open   ESC exit".format(fps),
            (32, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (190, 200, 212),
            1,
        )
        cv2.imshow("Volume Control", image)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        if key in (ord("c"), ord("C")):
            if gap_ratio is None:
                calibration_message = "Closed calibration needs a visible hand"
            elif gap_ratio >= open_gap_ratio - MIN_CALIBRATION_SPAN:
                calibration_message = "Close fingers more before pressing C"
            else:
                closed_gap_ratio = gap_ratio
                calibration_message = "Closed-gap calibration saved"
        elif key in (ord("o"), ord("O")):
            if gap_ratio is None:
                calibration_message = "Open calibration needs a visible hand"
            elif gap_ratio <= closed_gap_ratio + MIN_CALIBRATION_SPAN:
                calibration_message = "Spread fingers more before pressing O"
            else:
                open_gap_ratio = gap_ratio
                calibration_message = "Open-gap calibration saved"
finally:
    if hasattr(hands_classifier, "close"):
        hands_classifier.close()
    if capture is not None:
        capture.release()
    if audio is not None:
        audio.close()
    cv2.destroyAllWindows()
