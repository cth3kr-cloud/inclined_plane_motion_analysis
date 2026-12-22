# -*- coding: utf-8 -*-
"""
Rolling Motion Analysis v2.2

경사면 위 원기둥의 병진 운동과 회전 운동을 5회 반복 영상으로 분석합니다.

주요 개선 사항
1. 빨간색 중심 마커와 파란색 가장자리 마커를 한 쌍으로 추적
2. 이전 위치와 속도로 다음 위치를 예측하고, 마커 사이 거리·회전각 연속성을 함께 검사
3. 짧은 추적 누락만 보간하고, 누락 프레임과 추적 품질을 별도 CSV로 저장
4. 전체 구간 2차식 가정을 기본 계산에서 제거
5. 각 시점 주변의 국소 다항식 회귀로 위치·각도의 1차/2차 미분 계산
6. 카메라가 고정된 조건에 맞춰 첫 번째 영상에서 한 번 보정하고 5개 영상에 재사용
7. 개별 측정값, 5회 평균·표준편차, 추적 영상, 그래프 및 분석 정보를 저장

설치:
    pip install opencv-python numpy pandas scipy matplotlib

중요한 보정 안내:
- 기본 모드에서는 첫 번째 영상의 운동 시작 프레임부터 마지막 프레임까지 실제 이동한 거리를 입력합니다.
- 현재 사용자의 측정값은 약 732 mm입니다. 측정 오차(±mm)도 함께 입력하면 길이 단위 결과에 불확도를 전파합니다.
- 첫 영상에서 계산한 픽셀 환산값은 고정 카메라 조건에 맞춰 나머지 영상에 재사용합니다.
- 5개 영상의 카메라 위치, 해상도, 화면 자르기, 줌이 같아야 합니다.
- CALIBRATION_MODE를 two_reference_points로 바꾸면, 별도의 실제 거리 기준점 2개를 클릭하는 보정 방식도 사용할 수 있습니다.

주의:
- OpenCV의 프레임 번호/FPS를 시간으로 사용합니다. 가변 프레임률(VFR) 영상은 시간 오차가 생길 수 있습니다.
- 회전각은 영상 평면에서 빨간색 중심 마커와 파란색 가장자리 마커를 잇는 벡터로 측정합니다.
- 실제 구의 반지름을 별도로 측정하지 않았으므로, 무미끄럼 조건의 정량 검증은 이 코드의 기본 결과에 포함하지 않습니다.
"""

from pathlib import Path
import math
import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import UnivariateSpline
from scipy.integrate import cumulative_trapezoid


# ============================================================
# 1. 사용자가 조정할 설정
# ============================================================

REQUIRED_VIDEO_COUNT = 4

# 색상 검출 범위(HSV)
RED_HSV_RANGES = [
    ((0, 85, 65), (13, 255, 255)),
    ((167, 85, 65), (180, 255, 255)),
]
BLUE_HSV_RANGE = ((88, 55, 40), (137, 255, 255))

# 마커 후보 검출
MIN_MARKER_AREA = 5
MAX_MARKER_AREA = 1800
MIN_CIRCULARITY = 0.12

# 빨간색 중심과 파란색 가장자리 후보 쌍의 거리 범위(px)
MIN_PAIR_DISTANCE_PX = 5.0
MAX_PAIR_DISTANCE_PX = 90.0

# 추적 게이트
MAX_CENTER_JUMP_PX = 115.0
MAX_EDGE_JUMP_PX = 90.0
PAIR_RADIUS_MIN_RATIO = 0.55
PAIR_RADIUS_MAX_RATIO = 1.55
MAX_PAIR_ANGLE_STEP_RAD = 2.55
MAX_PAIR_SCORE = 3.25

# 누락 처리: 연속 2프레임 이하만 보간
MAX_INTERPOLATE_GAP = 2

# 운동 시작 자동 검출
MOTION_START_THRESHOLD_PX = 3.0
MOTION_START_PERSIST_FRAMES = 3
INITIAL_CHECK_FRAMES = 3
# 시작 프레임을 수동으로 지정하려면 예: [3, 2, 4, 3, 2]
# 자동 검출을 사용하려면 [None, None, None, None, None]
MANUAL_START_FRAMES = [None, None, None, None, None]

# 국소 다항식 미분 설정
LOCAL_POLY_WINDOW = 11  # 샘플 영상에서 9프레임보다 2차 미분 변동이 작아 11을 기본값으로 사용
LOCAL_POLY_ORDER = 2

# 미분 창 양끝은 비대칭 회귀가 사용되므로 결과에 신뢰도 플래그를 추가합니다.
DERIVATIVE_EDGE_FLAG = True

# 각가속도 추정 비교 설정
ANGLE_WINDOWS_FRAMES = (7, 9, 11, 13)
ANGLE_POLY_ORDERS = (2, 3)
SPLINE_SMOOTHING_FACTORS = (0.5, 1.0, 2.0, 4.0, 8.0)
SYNTHETIC_REPEATS = 30
MONTE_CARLO_REPEATS = 50
METHOD_STABILITY_REPEATS = 25
SYNTHETIC_RANDOM_SEED = 20261223

# 투영 왜곡 진단 기준(마커 간격 변동을 이용한 경고 기준이며, 카메라 기하를 완전히 보정하지는 않음)
MARKER_RADIUS_CV_WARNING = 0.03
PROJECTION_HARMONIC_WARNING = 0.02

# 길이 보정 방식
# "known_travel_distance": 영상에서 추적한 원기둥의 시작~끝 실제 이동 거리를 이용(기본값)
# "two_reference_points": 한 프레임에서 실제 거리 기준점 2개를 직접 클릭
CALIBRATION_MODE = "known_travel_distance"
KNOWN_TRAVEL_DISTANCE_MM = 732.0
# 실제 거리의 추정 불확도(±mm). 실행 중 GUI에서 입력할 수 있습니다.
KNOWN_TRAVEL_DISTANCE_UNCERTAINTY_MM = 0.0

# 카메라가 고정되어 있다면 첫 번째 영상에서만 보정
CALIBRATE_EACH_VIDEO = False

# 저장 설정
SAVE_TRACKING_VIDEO = True
SHOW_GRAPHS = True

# GUI에서 영상 표시 크기
CALIBRATION_DISPLAY_WIDTH = 1100
CALIBRATION_DISPLAY_HEIGHT = 700

VARIABLES = [
    "position_m",
    "velocity_m_s",
    "acceleration_m_s2",
    "angle_rad",
    "angular_velocity_rad_s",
    "angular_acceleration_rad_s2",
]

SCALE_UNCERTAINTY_VARIABLES = [
    "position_scale_uncertainty_m",
    "velocity_scale_uncertainty_m_s",
    "acceleration_scale_uncertainty_m_s2",
]


# ============================================================
# 2. 파일 선택 및 사용자 입력
# ============================================================

def create_hidden_root():
    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except tk.TclError:
        pass
    return root


def select_videos(root):
    paths = filedialog.askopenfilenames(
        parent=root,
        title=f"분석할 동영상 {REQUIRED_VIDEO_COUNT}개를 선택하세요",
        filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.m4v"), ("All files", "*.*")],
    )
    paths = [Path(path) for path in paths]
    if len(paths) != REQUIRED_VIDEO_COUNT:
        raise ValueError(
            f"동영상은 정확히 {REQUIRED_VIDEO_COUNT}개를 선택해야 합니다. "
            f"현재 선택 개수: {len(paths)}개"
        )
    resolved = [path.resolve() for path in paths]
    if len(set(resolved)) != REQUIRED_VIDEO_COUNT:
        raise ValueError("서로 다른 동영상 5개를 선택해야 합니다.")
    return paths


def select_output_folder(root):
    folder = filedialog.askdirectory(
        parent=root,
        title="분석 결과를 저장할 폴더를 선택하세요",
        mustexist=False,
    )
    if not folder:
        raise ValueError("결과 저장 폴더가 선택되지 않았습니다.")
    output_dir = Path(folder)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def ask_calibration_distance_mm(root):
    distance_mm = simpledialog.askfloat(
        "실제 이동 거리 입력",
        "첫 번째 영상에서 원기둥의 운동 시작 시점부터 마지막 시점까지 실제 이동한 거리를 mm로 입력하세요.\n\n"
        "현재 측정값: 약 732 mm",
        parent=root,
        minvalue=1.0,
        initialvalue=KNOWN_TRAVEL_DISTANCE_MM,
    )
    if distance_mm is None:
        raise ValueError("실제 이동 거리가 입력되지 않았습니다.")

    uncertainty_mm = simpledialog.askfloat(
        "거리 측정 불확도 입력",
        "위 이동 거리의 추정 오차를 ±mm로 입력하세요.\n"
        "예: ±3 mm로 판단한다면 3 입력\n"
        "정확한 값을 모르면 0 입력(불확도 전파는 계산되지 않음)",
        parent=root,
        minvalue=0.0,
        initialvalue=KNOWN_TRAVEL_DISTANCE_UNCERTAINTY_MM,
    )
    if uncertainty_mm is None:
        raise ValueError("거리 측정 불확도가 입력되지 않았습니다.")
    if uncertainty_mm >= distance_mm:
        raise ValueError("거리 측정 불확도는 실제 이동 거리보다 작아야 합니다.")
    return float(distance_mm), float(uncertainty_mm)


def read_video_metadata(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"동영상을 열 수 없습니다: {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, first_frame = cap.read()
    cap.release()
    if not ok or first_frame is None:
        raise RuntimeError(f"첫 프레임을 읽을 수 없습니다: {video_path}")
    if not np.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError(f"영상 정보(FPS/해상도)가 올바르지 않습니다: {video_path}")
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "first_frame": first_frame,
    }


# ============================================================
# 3. 2점 길이 보정
# ============================================================

def calibrate_video(video_path, real_distance_mm, trial_number=1):
    metadata = read_video_metadata(video_path)
    frame = metadata["first_frame"]
    height, width = frame.shape[:2]
    display_scale = min(
        CALIBRATION_DISPLAY_WIDTH / width,
        CALIBRATION_DISPLAY_HEIGHT / height,
        1.0,
    )
    display_size = (int(round(width * display_scale)), int(round(height * display_scale)))
    points = []
    window_name = f"Rolling Motion Analysis v2.2 - Calibration {trial_number}"

    def mouse_callback(event, x, y, flags, userdata):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            original_x = float(x) / display_scale
            original_y = float(y) / display_scale
            points.append((original_x, original_y))
            print(f"보정점 {len(points)}: ({original_x:.1f}, {original_y:.1f}) px")

    print("\n[길이 보정]")
    print("1. 실제 거리를 알고 있는 두 지점을 클릭하세요.")
    print("2. 첫 점은 위쪽(시작 쪽), 두 번째 점은 아래쪽(이동 방향)에 둡니다.")
    print("3. 두 점은 구슬의 이동 방향과 평행한 선 위에 두세요.")
    print("4. Enter: 완료 / R: 다시 선택 / ESC: 취소")

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, display_size[0], display_size[1])
    cv2.setMouseCallback(window_name, mouse_callback)
    try:
        while True:
            display = cv2.resize(frame, display_size, interpolation=cv2.INTER_AREA)
            cv2.putText(
                display,
                "Click point 1 (start), then point 2 (end) | ENTER: finish | R: reset | ESC: cancel",
                (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA,
            )
            display_points = []
            for idx, point in enumerate(points):
                p = (int(round(point[0] * display_scale)), int(round(point[1] * display_scale)))
                display_points.append(p)
                cv2.circle(display, p, 7, (0, 255, 0), -1)
                cv2.putText(display, str(idx + 1), (p[0] + 8, p[1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            if len(display_points) == 2:
                cv2.line(display, display_points[0], display_points[1], (0, 255, 0), 2)
            cv2.imshow(window_name, display)
            key = cv2.waitKey(20) & 0xFF
            if key in (10, 13) and len(points) == 2:
                break
            if key == ord("r"):
                points.clear()
            if key == 27:
                raise ValueError("길이 보정이 취소되었습니다.")
    finally:
        cv2.destroyWindow(window_name)

    p1 = np.asarray(points[0], dtype=float)
    p2 = np.asarray(points[1], dtype=float)
    vector = p2 - p1
    pixel_distance = float(np.linalg.norm(vector))
    if pixel_distance < 5.0:
        raise ValueError("보정점 사이의 픽셀 거리가 너무 짧습니다. 다시 보정하세요.")

    unit_vector = vector / pixel_distance
    real_distance_m = real_distance_mm / 1000.0
    pixels_per_meter = pixel_distance / real_distance_m

    return {
        "unit_vector": unit_vector,
        "pixels_per_meter": float(pixels_per_meter),
        "pixel_distance": pixel_distance,
        "real_distance_mm": float(real_distance_mm),
        "real_distance_m": float(real_distance_m),
        "point1_x_px": float(p1[0]),
        "point1_y_px": float(p1[1]),
        "point2_x_px": float(p2[0]),
        "point2_y_px": float(p2[1]),
        "width": width,
        "height": height,
    }


# ============================================================
# 4. 색상 마커 후보 검출
# ============================================================

def contour_candidates(mask):
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not (MIN_MARKER_AREA <= area <= MAX_MARKER_AREA):
            continue
        perimeter = float(cv2.arcLength(contour, True))
        if perimeter <= 0:
            continue
        circularity = float(4.0 * math.pi * area / (perimeter * perimeter))
        if circularity < MIN_CIRCULARITY:
            continue
        moments = cv2.moments(contour)
        if abs(moments["m00"]) < 1e-12:
            continue
        x = float(moments["m10"] / moments["m00"])
        y = float(moments["m01"] / moments["m00"])
        candidates.append((x, y, area, circularity))
    return candidates


def detect_marker_candidates(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red_mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in RED_HSV_RANGES:
        red_mask |= cv2.inRange(
            hsv, np.asarray(lower, dtype=np.uint8), np.asarray(upper, dtype=np.uint8)
        )
    blue_lower, blue_upper = BLUE_HSV_RANGE
    blue_mask = cv2.inRange(
        hsv,
        np.asarray(blue_lower, dtype=np.uint8),
        np.asarray(blue_upper, dtype=np.uint8),
    )
    return contour_candidates(red_mask), contour_candidates(blue_mask)


def predict_from_history(history, frame_index):
    """(frame_index, (x,y)) 이력으로 등속도 예측값을 계산합니다."""
    if not history:
        return None
    last_frame, last_point = history[-1]
    if len(history) < 2:
        return np.asarray(last_point, dtype=float)
    prev_frame, prev_point = history[-2]
    frame_gap = last_frame - prev_frame
    if frame_gap <= 0:
        return np.asarray(last_point, dtype=float)
    velocity_per_frame = (
        np.asarray(last_point, dtype=float) - np.asarray(prev_point, dtype=float)
    ) / frame_gap
    return np.asarray(last_point, dtype=float) + velocity_per_frame * (frame_index - last_frame)


def count_initial_pair_candidates(red_candidates, blue_candidates):
    count = 0
    for red in red_candidates:
        for blue in blue_candidates:
            distance = math.hypot(red[0] - blue[0], red[1] - blue[1])
            if MIN_PAIR_DISTANCE_PX <= distance <= MAX_PAIR_DISTANCE_PX:
                count += 1
    return count


def choose_initial_pair(red_candidates, blue_candidates):
    possible_pairs = []
    for red in red_candidates:
        for blue in blue_candidates:
            distance = math.hypot(red[0] - blue[0], red[1] - blue[1])
            if MIN_PAIR_DISTANCE_PX <= distance <= MAX_PAIR_DISTANCE_PX:
                # 마커 크기와 원형성을 고려하되, 너무 작은 잡음 후보를 덜 선호합니다.
                quality = (
                    0.35 * min(red[2], 250.0) / 250.0
                    + 0.35 * min(blue[2], 250.0) / 250.0
                    + 0.15 * red[3]
                    + 0.15 * blue[3]
                )
                possible_pairs.append((quality, red, blue, distance))
    if not possible_pairs:
        return None
    possible_pairs.sort(key=lambda item: item[0], reverse=True)
    return possible_pairs[0][1], possible_pairs[0][2], possible_pairs[0][3], 0.0


def choose_pair_jointly(
    red_candidates,
    blue_candidates,
    center_history,
    edge_history,
    baseline_radius,
    previous_vector,
    frame_index,
):
    """중심·가장자리 마커를 따로 고르지 않고 가능한 모든 쌍을 함께 평가합니다."""
    if not red_candidates or not blue_candidates or baseline_radius is None:
        return None

    predicted_center = predict_from_history(center_history, frame_index)
    predicted_edge = predict_from_history(edge_history, frame_index)

    possible_pairs = []
    for red in red_candidates:
        for blue in blue_candidates:
            center = np.asarray(red[:2], dtype=float)
            edge = np.asarray(blue[:2], dtype=float)
            vector = edge - center
            radius = float(np.linalg.norm(vector))
            if radius < MIN_PAIR_DISTANCE_PX or radius > MAX_PAIR_DISTANCE_PX:
                continue
            if radius < baseline_radius * PAIR_RADIUS_MIN_RATIO:
                continue
            if radius > baseline_radius * PAIR_RADIUS_MAX_RATIO:
                continue

            if predicted_center is not None:
                center_error = float(np.linalg.norm(center - predicted_center))
                if center_error > MAX_CENTER_JUMP_PX:
                    continue
            else:
                center_error = 0.0

            if predicted_edge is not None:
                edge_error = float(np.linalg.norm(edge - predicted_edge))
                if edge_error > MAX_EDGE_JUMP_PX:
                    continue
            else:
                edge_error = 0.0

            vector_angle = math.atan2(vector[1], vector[0])
            angle_error = 0.0
            if previous_vector is not None:
                previous_angle = math.atan2(previous_vector[1], previous_vector[0])
                angle_delta = math.atan2(
                    math.sin(vector_angle - previous_angle),
                    math.cos(vector_angle - previous_angle),
                )
                angle_error = abs(angle_delta)
                if angle_error > MAX_PAIR_ANGLE_STEP_RAD:
                    continue

            radius_error = abs(radius - baseline_radius) / max(baseline_radius, 1e-6)
            # 낮은 점수가 더 좋은 쌍입니다.
            score = (
                0.75 * center_error / MAX_CENTER_JUMP_PX
                + 0.30 * edge_error / MAX_EDGE_JUMP_PX
                + 0.90 * radius_error
                + 0.25 * angle_error / math.pi
                + 0.06 * (2.0 - red[3] - blue[3])
            )
            possible_pairs.append((score, red, blue, radius))

    if not possible_pairs:
        return None
    possible_pairs.sort(key=lambda item: item[0])
    best = possible_pairs[0]
    if best[0] > MAX_PAIR_SCORE:
        return None
    return best[1], best[2], best[3], float(best[0])


# ============================================================
# 5. 누락 보간 및 운동 시작점 검출
# ============================================================

def fill_short_gaps(values, max_gap=MAX_INTERPOLATE_GAP):
    values = np.asarray(values, dtype=float).copy()
    valid = np.isfinite(values)
    if np.all(valid):
        return values, np.zeros(len(values), dtype=bool)
    missing_indices = np.where(~valid)[0]
    interpolated = np.zeros(len(values), dtype=bool)
    if not np.any(valid):
        return values, interpolated

    # 연속 누락 구간별로 길이를 확인합니다.
    starts = []
    ends = []
    idx = 0
    while idx < len(values):
        if valid[idx]:
            idx += 1
            continue
        start = idx
        while idx < len(values) and not valid[idx]:
            idx += 1
        starts.append(start)
        ends.append(idx - 1)

    for start, end in zip(starts, ends):
        gap_length = end - start + 1
        if gap_length > max_gap or start == 0 or end == len(values) - 1:
            continue
        left = start - 1
        right = end + 1
        values[start:end + 1] = np.linspace(values[left], values[right], gap_length + 2)[1:-1]
        interpolated[start:end + 1] = True

    return values, interpolated


def detect_motion_start(position_px, trial_number):
    manual_value = MANUAL_START_FRAMES[trial_number - 1]
    if manual_value is not None:
        manual_value = int(manual_value)
        if not (0 <= manual_value < len(position_px) - 6):
            raise ValueError(
                f"Trial {trial_number}: MANUAL_START_FRAMES 값이 프레임 범위를 벗어났습니다."
            )
        return manual_value

    position_px = np.asarray(position_px, dtype=float)
    check_count = min(INITIAL_CHECK_FRAMES, len(position_px))
    if check_count >= 2 and np.ptp(position_px[:check_count]) >= 0.8 * MOTION_START_THRESHOLD_PX:
        return 0

    baseline = float(np.median(position_px[:check_count]))
    displacement = position_px - baseline
    moving = displacement >= MOTION_START_THRESHOLD_PX
    persist = max(2, int(MOTION_START_PERSIST_FRAMES))
    for idx in range(0, len(moving) - persist + 1):
        if np.all(moving[idx:idx + persist]):
            return max(0, idx - 1)
    return 0


# ============================================================
# 6. 국소 다항식 회귀로 미분
# ============================================================

def local_polynomial_differentiate(time_values, signal_values, window=LOCAL_POLY_WINDOW, order=LOCAL_POLY_ORDER):
    """각 프레임 주변의 국소 다항식을 적합해 위치/각도와 1·2차 미분을 계산합니다.

    전체 영상에 하나의 2차식을 강제로 맞추지 않습니다.
    각 시점마다 실제 시간값을 사용하므로 FPS가 다른 영상에도 적용할 수 있습니다.
    """
    time_values = np.asarray(time_values, dtype=float)
    signal_values = np.asarray(signal_values, dtype=float)
    n = len(signal_values)
    if n < 5:
        raise ValueError(f"국소 미분을 계산하기에는 프레임 수가 너무 적습니다({n}개).")
    if len(time_values) != n or not np.all(np.isfinite(signal_values)):
        raise ValueError("시간 또는 신호 데이터에 잘못된 값이 있습니다.")

    actual_window = min(int(window), n if n % 2 == 1 else n - 1)
    if actual_window % 2 == 0:
        actual_window -= 1
    actual_order = min(int(order), actual_window - 1)
    if actual_window < 5 or actual_order < 2:
        raise ValueError("국소 다항식 창 길이 또는 차수가 너무 작습니다.")

    half = actual_window // 2
    smoothed = np.full(n, np.nan)
    first = np.full(n, np.nan)
    second = np.full(n, np.nan)
    residual_rmse = np.full(n, np.nan)

    for i in range(n):
        left = max(0, min(i - half, n - actual_window))
        right = left + actual_window
        indices = np.arange(left, right)
        local_time = time_values[indices] - time_values[i]
        local_signal = signal_values[indices]
        try:
            coefficients = np.polyfit(local_time, local_signal, actual_order)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
            raise RuntimeError(f"{i}번째 프레임의 국소 회귀에 실패했습니다: {error}") from error

        fitted = np.polyval(coefficients, local_time)
        smoothed[i] = float(np.polyval(coefficients, 0.0))
        first[i] = float(coefficients[-2])
        second[i] = float(2.0 * coefficients[-3]) if actual_order >= 2 else np.nan
        residual_rmse[i] = float(np.sqrt(np.mean((local_signal - fitted) ** 2)))

    info = {
        "method": "local_polynomial_regression",
        "window_frames": actual_window,
        "polynomial_order": actual_order,
        "mean_local_fit_rmse": float(np.nanmean(residual_rmse)),
        "median_local_fit_rmse": float(np.nanmedian(residual_rmse)),
        "edge_unreliable_frames_each_side": half,
    }
    return smoothed, first, second, residual_rmse, info


# ============================================================
# 6-1. 각가속도 추정 방법 비교 및 합성 데이터 검증
# ============================================================

def estimate_angle_noise_sigma(angle_values):
    """2차 차분의 MAD로 고주파 각도 잡음을 거칠게 추정합니다.

    실제 가속도 변화도 2차 차분에 포함될 수 있으므로, 정밀한 계측 오차가 아니라
    합성 검증과 Monte Carlo 민감도 분석에 사용하는 근사값입니다.
    """
    values = np.asarray(angle_values, dtype=float)
    if len(values) < 5:
        return 1e-6
    second_difference = np.diff(values, n=2)
    median = float(np.median(second_difference))
    mad = float(np.median(np.abs(second_difference - median)))
    sigma = mad / (0.67448975 * math.sqrt(6.0))
    return float(max(sigma, 1e-6))


def build_angle_method_specs(n_samples, noise_sigma):
    specs = []
    for order in ANGLE_POLY_ORDERS:
        for window in ANGLE_WINDOWS_FRAMES:
            if window <= n_samples and window >= order + 2:
                specs.append({
                    "method_key": f"local_poly_order{order}_w{window}",
                    "method": "local_polynomial",
                    "polynomial_order": int(order),
                    "window_frames": int(window),
                    "smoothing_factor": np.nan,
                    "spline_s": np.nan,
                })
    for factor in SPLINE_SMOOTHING_FACTORS:
        specs.append({
            "method_key": f"smoothing_spline_s{factor:g}",
            "method": "smoothing_spline",
            "polynomial_order": 3,
            "window_frames": np.nan,
            "smoothing_factor": float(factor),
            "spline_s": float(factor * n_samples * noise_sigma ** 2),
        })
    return specs


def evaluate_angle_method(time_values, angle_values, spec):
    time_values = np.asarray(time_values, dtype=float)
    angle_values = np.asarray(angle_values, dtype=float)
    if spec["method"] == "local_polynomial":
        smooth, omega, alpha, residual, info = local_polynomial_differentiate(
            time_values,
            angle_values,
            window=int(spec["window_frames"]),
            order=int(spec["polynomial_order"]),
        )
        return smooth, omega, alpha, residual, info

    spline = UnivariateSpline(
        time_values,
        angle_values,
        k=3,
        s=float(spec["spline_s"]),
    )
    smooth = np.asarray(spline(time_values), dtype=float)
    omega = np.asarray(spline.derivative(1)(time_values), dtype=float)
    alpha = np.asarray(spline.derivative(2)(time_values), dtype=float)
    residual = np.abs(angle_values - smooth)
    info = {
        "method": "smoothing_spline",
        "window_frames": np.nan,
        "polynomial_order": 3,
        "mean_local_fit_rmse": float(np.sqrt(np.mean((angle_values - smooth) ** 2))),
        "median_local_fit_rmse": float(np.median(residual)),
        "edge_unreliable_frames_each_side": max(6, len(time_values) // 10),
    }
    return smooth, omega, alpha, residual, info


def make_synthetic_angle_cases(time_values):
    """생성한 각가속도를 아는 세 종류의 각도 신호를 반환합니다."""
    t = np.asarray(time_values, dtype=float)
    duration = max(float(t[-1] - t[0]), 1e-6)
    tau = t - t[0]
    omega0 = 0.35

    alpha_constant = np.full_like(t, 2.0)
    omega_constant = omega0 + cumulative_trapezoid(alpha_constant, tau, initial=0.0)
    theta_constant = cumulative_trapezoid(omega_constant, tau, initial=0.0)

    alpha_smooth = 1.8 + 0.9 * np.sin(2.0 * np.pi * tau / duration)
    omega_smooth = omega0 + cumulative_trapezoid(alpha_smooth, tau, initial=0.0)
    theta_smooth = cumulative_trapezoid(omega_smooth, tau, initial=0.0)

    transition_width = max(duration * 0.075, 1e-4)
    alpha_transition = 1.1 + 1.7 * 0.5 * (
        1.0 + np.tanh((tau - 0.52 * duration) / transition_width)
    )
    omega_transition = omega0 + cumulative_trapezoid(alpha_transition, tau, initial=0.0)
    theta_transition = cumulative_trapezoid(omega_transition, tau, initial=0.0)

    return {
        "constant_acceleration": (theta_constant, alpha_constant),
        "smoothly_varying_acceleration": (theta_smooth, alpha_smooth),
        "changing_acceleration_transition": (theta_transition, alpha_transition),
    }


def synthetic_method_benchmark(time_values, noise_sigma, specs, repeats=SYNTHETIC_REPEATS):
    """각 방법의 각가속도 오차를 잡음이 포함된 합성 신호에서 비교합니다.

    결과는 합성 시나리오에 대한 성능 비교일 뿐 실제 영상의 참값 오차를 뜻하지 않습니다.
    """
    rng = np.random.default_rng(SYNTHETIC_RANDOM_SEED)
    cases = make_synthetic_angle_cases(time_values)
    n = len(time_values)
    edge = min(6, max(2, n // 5))
    core = slice(edge, n - edge)
    rows = []

    for spec in specs:
        case_errors = {}
        all_errors = []
        for case_name, (true_angle, true_alpha) in cases.items():
            errors = []
            for _ in range(int(repeats)):
                noisy_angle = true_angle + rng.normal(0.0, noise_sigma, size=n)
                try:
                    _, _, estimated_alpha, _, _ = evaluate_angle_method(
                        time_values, noisy_angle, spec
                    )
                    valid = np.isfinite(estimated_alpha[core]) & np.isfinite(true_alpha[core])
                    if np.any(valid):
                        rmse = float(np.sqrt(np.mean(
                            (estimated_alpha[core][valid] - true_alpha[core][valid]) ** 2
                        )))
                        errors.append(rmse)
                except Exception:
                    continue
            score = float(np.mean(errors)) if errors else np.inf
            case_errors[f"synthetic_rmse_{case_name}_rad_s2"] = score
            all_errors.extend(errors)

        rows.append({
            **spec,
            **case_errors,
            "synthetic_mean_rmse_rad_s2": float(np.mean(all_errors)) if all_errors else np.inf,
            "synthetic_repeat_count": int(repeats),
            "synthetic_noise_sigma_rad": float(noise_sigma),
            "synthetic_core_excluded_frames_each_side": edge,
        })

    rows.sort(key=lambda row: row["synthetic_mean_rmse_rad_s2"])
    return rows


def projection_harmonic_diagnostic(marker_radius, angle_values):
    """마커 간격의 2배각 주기 변화를 이용해 비스듬한 단면 투영 가능성을 진단합니다."""
    radius = np.asarray(marker_radius, dtype=float)
    angle = np.asarray(angle_values, dtype=float)
    mean_radius = float(np.mean(radius)) if len(radius) else np.nan
    cv = float(np.std(radius, ddof=1) / mean_radius) if len(radius) > 1 and mean_radius > 0 else np.nan
    if len(radius) < 8 or np.ptp(angle) < 0.5 or not np.isfinite(mean_radius) or mean_radius <= 0:
        return cv, np.nan
    design = np.column_stack([np.ones(len(angle)), np.cos(2.0 * angle), np.sin(2.0 * angle)])
    coefficients, *_ = np.linalg.lstsq(design, radius, rcond=None)
    harmonic_amplitude = float(np.hypot(coefficients[1], coefficients[2]) / mean_radius)
    return cv, harmonic_amplitude


def choose_and_validate_angle_derivative(time_values, angle_values):
    noise_sigma = estimate_angle_noise_sigma(angle_values)
    specs = build_angle_method_specs(len(angle_values), noise_sigma)
    if not specs:
        raise RuntimeError("각가속도 비교에 필요한 표본 수가 부족합니다.")

    benchmark_rows = synthetic_method_benchmark(time_values, noise_sigma, specs)
    # 합성 데이터 오차와 실제 각도 데이터에 작은 측정 잡음을 추가했을 때의
    # 각가속도 민감도를 함께 고려합니다. 매끄럽기만 한 방법이 자동 선택되지 않도록 합니다.
    rng_stability = np.random.default_rng(SYNTHETIC_RANDOM_SEED + 2)
    specs_by_key = {spec["method_key"]: spec for spec in specs}
    edge_core = min(6, max(2, len(angle_values) // 5))
    for row in benchmark_rows:
        spec = specs_by_key[row["method_key"]]
        perturbed_alphas = []
        for _ in range(METHOD_STABILITY_REPEATS):
            perturbed = angle_values + rng_stability.normal(0.0, noise_sigma, size=len(angle_values))
            try:
                _, _, perturbed_alpha, _, _ = evaluate_angle_method(time_values, perturbed, spec)
                perturbed_alphas.append(perturbed_alpha)
            except Exception:
                continue
        if len(perturbed_alphas) >= 2:
            perturbation_sd = np.std(np.vstack(perturbed_alphas), axis=0, ddof=1)
            method_noise_sd = float(np.nanmean(perturbation_sd[edge_core:-edge_core]))
        else:
            method_noise_sd = np.inf
        row["actual_mc_alpha_noise_sd_mean_rad_s2"] = method_noise_sd
        row["composite_selection_score_rad_s2"] = float(np.hypot(
            row["synthetic_mean_rmse_rad_s2"], method_noise_sd
        ))

    benchmark_rows.sort(key=lambda row: row["composite_selection_score_rad_s2"])
    # 합성 참값에 대한 오차와 실제 영상의 잡음 민감도를 함께 고려한 잠정 선택입니다.
    # 실제 물리적 참값을 모르는 한, 이 점수가 실험의 절대 정확도를 보증하지는 않습니다.
    winner_key = benchmark_rows[0]["method_key"]
    winner_spec = specs_by_key[winner_key]
    smooth, omega, alpha, residual, fit_info = evaluate_angle_method(
        time_values, angle_values, winner_spec
    )
    edge_unreliable = int(fit_info.get("edge_unreliable_frames_each_side", 6))

    # 선택된 방법의 각가속도에 대해 각도 잡음만을 전파한 Monte Carlo 표준편차를 추정합니다.
    rng = np.random.default_rng(SYNTHETIC_RANDOM_SEED + 1)
    mc_alpha = []
    for _ in range(MONTE_CARLO_REPEATS):
        perturbed = angle_values + rng.normal(0.0, noise_sigma, size=len(angle_values))
        try:
            _, _, perturbed_alpha, _, _ = evaluate_angle_method(
                time_values, perturbed, winner_spec
            )
            mc_alpha.append(perturbed_alpha)
        except Exception:
            continue
    if mc_alpha:
        alpha_noise_sd = np.std(np.vstack(mc_alpha), axis=0, ddof=1)
    else:
        alpha_noise_sd = np.full(len(angle_values), np.nan)

    candidate_series = {"time_s": np.asarray(time_values, dtype=float)}
    for row in benchmark_rows:
        spec = specs_by_key[row["method_key"]]
        row["selected_for_primary_output"] = row["method_key"] == winner_key
        candidate_smooth, candidate_omega, candidate_alpha, candidate_residual, candidate_info = (
            evaluate_angle_method(time_values, angle_values, spec)
        )
        candidate_edge = int(candidate_info.get("edge_unreliable_frames_each_side", 6))
        start_core = min(candidate_edge, len(candidate_alpha) // 3)
        end_core = max(start_core + 1, len(candidate_alpha) - start_core)
        core_alpha = candidate_alpha[start_core:end_core]
        row["actual_alpha_mean_rad_s2"] = float(np.nanmean(core_alpha)) if len(core_alpha) else np.nan
        row["actual_alpha_std_rad_s2"] = float(np.nanstd(core_alpha, ddof=1)) if len(core_alpha) > 1 else np.nan
        row["actual_alpha_min_rad_s2"] = float(np.nanmin(core_alpha)) if len(core_alpha) else np.nan
        row["actual_alpha_max_rad_s2"] = float(np.nanmax(core_alpha)) if len(core_alpha) else np.nan
        candidate_series[f"alpha_{spec['method_key']}"] = candidate_alpha
        candidate_series[f"omega_{spec['method_key']}"] = candidate_omega

    candidate_series["alpha_selected"] = alpha
    candidate_series["alpha_selected_noise_sd"] = alpha_noise_sd

    fit_info.update({
        "method_key": winner_key,
        "estimated_angle_noise_sigma_rad": noise_sigma,
        "synthetic_validation_mean_rmse_rad_s2": benchmark_rows[0]["synthetic_mean_rmse_rad_s2"],
        "synthetic_validation_repeats": SYNTHETIC_REPEATS,
        "monte_carlo_repeats": len(mc_alpha),
        "edge_unreliable_frames_each_side": edge_unreliable,
        "selection_note": "합성 데이터 세 시나리오의 평균 RMSE 최소 방법(실제 참값에 대한 정확도 보증 아님)",
    })
    return smooth, omega, alpha, residual, alpha_noise_sd, fit_info, pd.DataFrame(benchmark_rows), pd.DataFrame(candidate_series)


# ============================================================
# 7. 한 동영상 분석
# ============================================================

def analyze_one_video(video_path, calibration, output_dir, trial_number, real_distance_mm=None, distance_uncertainty_mm=0.0):
    metadata = read_video_metadata(video_path)
    fps = metadata["fps"]
    width = metadata["width"]
    height = metadata["height"]
    frame_count = metadata["frame_count"]
    dt = 1.0 / fps

    if calibration is not None and (width != calibration["width"] or height != calibration["height"]):
        raise RuntimeError(
            f"{video_path.name}: 해상도({width}x{height})가 보정 영상 "
            f"({calibration['width']}x{calibration['height']})과 다릅니다. "
            "동일한 해상도와 자르기 설정의 영상을 사용하세요."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"동영상을 열 수 없습니다: {video_path}")

    center_positions = []
    edge_positions = []
    quality_rows = []
    center_history = []
    edge_history = []
    previous_vector = None
    baseline_radius = None
    frame_index = 0
    frame_timestamps_s = []
    initial_pair_candidate_count = np.nan

    tracking_writer = None
    if SAVE_TRACKING_VIDEO:
        tracking_path = output_dir / f"tracking_trial_{trial_number:02d}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        tracking_writer = cv2.VideoWriter(str(tracking_path), fourcc, fps, (width, height))
        if not tracking_writer.isOpened():
            tracking_writer = None
            print(f"[경고] Trial {trial_number}: 추적 영상 파일을 만들지 못했습니다.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            red_candidates, blue_candidates = detect_marker_candidates(frame)
            if baseline_radius is None:
                if frame_index == 0:
                    initial_pair_candidate_count = count_initial_pair_candidates(red_candidates, blue_candidates)
                selected = choose_initial_pair(red_candidates, blue_candidates)
            else:
                selected = choose_pair_jointly(
                    red_candidates,
                    blue_candidates,
                    center_history,
                    edge_history,
                    baseline_radius,
                    previous_vector,
                    frame_index,
                )

            detected = selected is not None
            score = np.nan
            pair_radius = np.nan
            if detected:
                red, blue, pair_radius, score = selected
                center_xy = np.asarray(red[:2], dtype=float)
                edge_xy = np.asarray(blue[:2], dtype=float)
                vector = edge_xy - center_xy
                if baseline_radius is None:
                    baseline_radius = float(pair_radius)

                center_history.append((frame_index, center_xy.copy()))
                edge_history.append((frame_index, edge_xy.copy()))
                center_history = center_history[-2:]
                edge_history = edge_history[-2:]
                previous_vector = vector.copy()
                center_positions.append(center_xy)
                edge_positions.append(edge_xy)
            else:
                center_xy = None
                edge_xy = None
                center_positions.append((np.nan, np.nan))
                edge_positions.append((np.nan, np.nan))

            timestamp_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            frame_timestamps_s.append(float(timestamp_s))

            quality_rows.append({
                "trial": trial_number,
                "frame": frame_index,
                "time_s": frame_index / fps,
                "red_candidate_count": len(red_candidates),
                "blue_candidate_count": len(blue_candidates),
                "pair_detected": bool(detected),
                "pair_score": score,
                "pair_radius_px": pair_radius,
                "initial_pair_candidate_count": initial_pair_candidate_count if frame_index == 0 else np.nan,
            })

            if tracking_writer is not None:
                preview = frame.copy()
                if detected:
                    cv2.circle(preview, tuple(np.round(center_xy).astype(int)), 9, (0, 255, 0), 2)
                    cv2.circle(preview, tuple(np.round(edge_xy).astype(int)), 9, (255, 255, 0), 2)
                    cv2.line(preview, tuple(np.round(center_xy).astype(int)),
                             tuple(np.round(edge_xy).astype(int)), (0, 255, 255), 2)
                    cv2.putText(preview, f"pair score={score:.2f}", (15, 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                else:
                    cv2.putText(preview, "PAIR NOT DETECTED", (15, 55),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                cv2.putText(preview, f"Trial {trial_number} | Frame {frame_index}",
                            (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
                tracking_writer.write(preview)

            frame_index += 1
    finally:
        cap.release()
        if tracking_writer is not None:
            tracking_writer.release()

    if frame_index < 7:
        raise RuntimeError(f"{video_path.name}: 분석할 프레임 수가 너무 적습니다({frame_index}개).")

    timestamp_array = np.asarray(frame_timestamps_s, dtype=float)
    timestamp_valid = (
        len(timestamp_array) == frame_index
        and np.all(np.isfinite(timestamp_array))
        and np.all(np.diff(timestamp_array) > 0)
    )
    if timestamp_valid:
        timestamp_array = timestamp_array - timestamp_array[0]
        timestamp_source = "CAP_PROP_POS_MSEC"
    else:
        timestamp_array = np.arange(frame_index, dtype=float) / fps
        timestamp_source = "frame_index_divided_by_fps_fallback"

    center_positions = np.asarray(center_positions, dtype=float)
    edge_positions = np.asarray(edge_positions, dtype=float)
    quality_df = pd.DataFrame(quality_rows)

    detected_mask = quality_df["pair_detected"].to_numpy(dtype=bool)
    detection_rate = float(np.mean(detected_mask))
    raw_missing_count = int(np.sum(~detected_mask))

    center_interpolated = np.zeros(frame_index, dtype=bool)
    edge_interpolated = np.zeros(frame_index, dtype=bool)
    for axis in (0, 1):
        center_positions[:, axis], center_interp = fill_short_gaps(center_positions[:, axis])
        edge_positions[:, axis], edge_interp = fill_short_gaps(edge_positions[:, axis])
        center_interpolated |= center_interp
        edge_interpolated |= edge_interp

    if np.isnan(center_positions).any() or np.isnan(edge_positions).any():
        missing_frames = np.where(~np.isfinite(center_positions[:, 0]) | ~np.isfinite(edge_positions[:, 0]))[0]
        preview = ", ".join(map(str, missing_frames[:12]))
        raise RuntimeError(
            f"{video_path.name}: {len(missing_frames)}개 프레임에서 마커 쌍 추적이 길게 누락되었습니다. "
            f"원시 검출률={detection_rate:.1%}, 누락 프레임 예시=[{preview}]. "
            "tracking_trial 영상을 확인하거나 HSV/추적 범위를 조정하세요."
        )

    interpolated_mask = center_interpolated | edge_interpolated
    quality_df["interpolated"] = interpolated_mask
    quality_df["tracking_valid_after_interpolation"] = True

    if calibration is None:
        if real_distance_mm is None or real_distance_mm <= 0:
            raise ValueError("이동 거리 기반 보정을 위해 실제 이동 거리(mm)가 필요합니다.")

        # 첫 영상에서 검출된 원기둥 중심의 시작~끝 변위 방향을 경사로 축으로 사용합니다.
        travel_vector = center_positions[-1] - center_positions[0]
        travel_pixel_norm = float(np.linalg.norm(travel_vector))
        if travel_pixel_norm < 5.0:
            raise RuntimeError("원기둥의 시작~끝 픽셀 변위가 너무 작아 길이 보정을 할 수 없습니다.")
        unit = travel_vector / travel_pixel_norm
        projected_all = center_positions @ unit
        start_index = detect_motion_start(projected_all, trial_number)
        pixel_distance = float(projected_all[-1] - projected_all[start_index])
        if pixel_distance <= 5.0:
            raise RuntimeError("운동 시작점부터 마지막 프레임까지의 이동 거리가 너무 작습니다.")

        real_distance_m = float(real_distance_mm) / 1000.0
        pixels_per_meter = pixel_distance / real_distance_m
        calibration = {
            "unit_vector": unit,
            "pixels_per_meter": float(pixels_per_meter),
            "pixel_distance": pixel_distance,
            "real_distance_mm": float(real_distance_mm),
            "real_distance_uncertainty_mm": float(distance_uncertainty_mm),
            "relative_scale_uncertainty": float(distance_uncertainty_mm / real_distance_mm),
            "real_distance_m": real_distance_m,
            "point1_x_px": float(center_positions[start_index, 0]),
            "point1_y_px": float(center_positions[start_index, 1]),
            "point2_x_px": float(center_positions[-1, 0]),
            "point2_y_px": float(center_positions[-1, 1]),
            "width": width,
            "height": height,
            "calibration_mode": "known_travel_distance",
        }
        print(
            f"[보정 완료] Trial {trial_number}: 실제 이동 거리={real_distance_mm:.1f} mm, "
            f"영상 이동 거리={pixel_distance:.2f} px, "
            f"환산값={pixels_per_meter:.2f} px/m"
        )
    else:
        unit = np.asarray(calibration["unit_vector"], dtype=float)
        pixels_per_meter = float(calibration["pixels_per_meter"])
        projected_all = center_positions @ unit
        start_index = detect_motion_start(projected_all, trial_number)
        if "calibration_mode" not in calibration:
            calibration["calibration_mode"] = "two_reference_points"

    center_xy = center_positions[start_index:]
    edge_xy = edge_positions[start_index:]
    projected_px = projected_all[start_index:]
    time_s = timestamp_array[start_index:] - timestamp_array[start_index]
    if len(time_s) > 1 and np.any(np.diff(time_s) <= 0):
        raise RuntimeError(f"{video_path.name}: 프레임 시간이 단조 증가하지 않습니다.")

    if len(projected_px) < 7:
        raise RuntimeError(f"{video_path.name}: 운동 시작 이후 프레임이 너무 적습니다.")

    position_raw_px = projected_px - projected_px[0]
    position_raw_m = position_raw_px / pixels_per_meter

    # 중심 마커에서 가장자리 마커로 향하는 벡터의 각도
    marker_vector = edge_xy - center_xy
    angle_raw_rad = np.unwrap(np.arctan2(-marker_vector[:, 1], marker_vector[:, 0]))
    angle_raw_rad = angle_raw_rad - angle_raw_rad[0]

    position_smooth_px, velocity_px_s, acceleration_px_s2, position_fit_rmse, position_fit_info = (
        local_polynomial_differentiate(time_s, position_raw_px)
    )
    # 국소 회귀의 끝점 편향으로 보정 거리와 최종 위치가 달라지지 않도록
    # 시작점과 끝점을 원시 측정 위치에 맞추는 선형 보정을 적용합니다.
    position_correction_start = position_raw_px[0] - position_smooth_px[0]
    position_correction_end = position_raw_px[-1] - position_smooth_px[-1]
    position_correction = np.linspace(
        position_correction_start, position_correction_end, len(position_raw_px)
    )
    position_correction_slope = (
        (position_correction_end - position_correction_start) / (time_s[-1] - time_s[0])
        if len(time_s) > 1 and time_s[-1] > time_s[0] else 0.0
    )
    position_smooth_px = position_smooth_px + position_correction
    velocity_px_s = velocity_px_s + position_correction_slope
    position_m = position_smooth_px / pixels_per_meter
    velocity_m_s = velocity_px_s / pixels_per_meter
    acceleration_m_s2 = acceleration_px_s2 / pixels_per_meter

    (
        angle_smooth_rad,
        angular_velocity_rad_s,
        angular_acceleration_rad_s2,
        angle_fit_rmse,
        angular_acceleration_noise_sd,
        angle_fit_info,
        angle_method_comparison_df,
        angle_candidate_series_df,
    ) = choose_and_validate_angle_derivative(time_s, angle_raw_rad)

    marker_radius = np.linalg.norm(marker_vector, axis=1)
    edge_half_window = max(
        int(position_fit_info["edge_unreliable_frames_each_side"]),
        int(angle_fit_info.get("edge_unreliable_frames_each_side", 0)),
    )
    derivative_edge_unreliable = np.zeros(len(time_s), dtype=bool)
    if DERIVATIVE_EDGE_FLAG and edge_half_window > 0:
        derivative_edge_unreliable[:edge_half_window] = True
        derivative_edge_unreliable[-edge_half_window:] = True
    # 누락 프레임을 보간한 주변도 미분 오차가 커질 수 있어 동일하게 낮은 신뢰도로 표시합니다.
    local_interpolated = interpolated_mask[start_index:]
    if np.any(local_interpolated):
        for index in np.where(local_interpolated)[0]:
            left = max(0, index - edge_half_window)
            right = min(len(time_s), index + edge_half_window + 1)
            derivative_edge_unreliable[left:right] = True

    relative_scale_uncertainty = float(calibration.get("relative_scale_uncertainty", 0.0))
    marker_radius_mean = float(np.mean(marker_radius))
    marker_radius_std = float(np.std(marker_radius, ddof=1)) if len(marker_radius) > 1 else 0.0
    marker_radius_cv, projection_harmonic_amplitude = projection_harmonic_diagnostic(
        marker_radius, angle_raw_rad
    )

    if np.ptp(angle_smooth_rad) > 0.1:
        rolling_fit = np.polyfit(angle_smooth_rad, position_smooth_px, 1)
        effective_rolling_radius_px = abs(float(rolling_fit[0]))
        rolling_pred = np.polyval(rolling_fit, angle_smooth_rad)
        rolling_r2 = float(
            1.0 - np.sum((position_smooth_px - rolling_pred) ** 2)
            / max(np.sum((position_smooth_px - np.mean(position_smooth_px)) ** 2), 1e-12)
        )
    else:
        effective_rolling_radius_px = np.nan
        rolling_r2 = np.nan

    positive_step_ratio = float(np.mean(np.diff(position_raw_m) >= -0.001)) if len(position_raw_m) > 1 else np.nan
    max_gap = 0
    gap = 0
    for is_detected in detected_mask:
        if is_detected:
            max_gap = max(max_gap, gap)
            gap = 0
        else:
            gap += 1
    max_gap = max(max_gap, gap)

    result = pd.DataFrame({
        "frame": np.arange(start_index, frame_index),
        "time_s": time_s,
        "center_x_px": center_xy[:, 0],
        "center_y_px": center_xy[:, 1],
        "edge_x_px": edge_xy[:, 0],
        "edge_y_px": edge_xy[:, 1],
        "marker_radius_px": marker_radius,
        "position_raw_m": position_raw_m,
        "position_m": position_m,
        "velocity_m_s": velocity_m_s,
        "acceleration_m_s2": acceleration_m_s2,
        "angle_raw_rad": angle_raw_rad,
        "angle_rad": angle_smooth_rad,
        "angular_velocity_rad_s": angular_velocity_rad_s,
        "angular_acceleration_rad_s2": angular_acceleration_rad_s2,
        "angular_acceleration_noise_sd_rad_s2": angular_acceleration_noise_sd,
        "position_scale_uncertainty_m": np.abs(position_m) * relative_scale_uncertainty,
        "velocity_scale_uncertainty_m_s": np.abs(velocity_m_s) * relative_scale_uncertainty,
        "acceleration_scale_uncertainty_m_s2": np.abs(acceleration_m_s2) * relative_scale_uncertainty,
        "derivative_edge_unreliable": derivative_edge_unreliable,
        "position_local_fit_rmse_px": position_fit_rmse,
        "angle_local_fit_rmse_rad": angle_fit_rmse,
        "interpolated": interpolated_mask[start_index:],
    })

    info = {
        "trial": trial_number,
        "video": video_path.name,
        "fps": fps,
        "timestamp_source": timestamp_source,
        "width": width,
        "height": height,
        "original_frame_count": frame_count,
        "analyzed_frame_count": len(result),
        "motion_start_frame": start_index,
        "pair_detection_rate": detection_rate,
        "raw_missing_frame_count": raw_missing_count,
        "interpolated_frame_count": int(np.sum(interpolated_mask)),
        "maximum_consecutive_missing_frames": max_gap,
        "pixels_per_meter": pixels_per_meter,
        "calibration_mode": calibration.get("calibration_mode", CALIBRATION_MODE),
        "calibration_distance_mm": calibration.get("real_distance_mm", real_distance_mm),
        "calibration_distance_uncertainty_mm": calibration.get("real_distance_uncertainty_mm", distance_uncertainty_mm),
        "relative_scale_uncertainty_pct": 100.0 * relative_scale_uncertainty,
        "initial_pair_candidate_count": initial_pair_candidate_count,
        "derivative_edge_unreliable_frames_each_side": edge_half_window,
        "derivative_edge_unreliable_frame_count": int(np.sum(derivative_edge_unreliable)),
        "calibration_pixel_distance": calibration.get("pixel_distance", np.nan),
        "total_displacement_m": float(position_raw_m[-1]),
        "positive_motion_step_ratio": positive_step_ratio,
        "mean_marker_radius_px": marker_radius_mean,
        "std_marker_radius_px": marker_radius_std,
        "marker_radius_cv": marker_radius_cv,
        "projection_harmonic_amplitude_pct": 100.0 * projection_harmonic_amplitude if np.isfinite(projection_harmonic_amplitude) else np.nan,
        "estimated_angle_noise_sigma_rad": angle_fit_info.get("estimated_angle_noise_sigma_rad", np.nan),
        "selected_angle_derivative_method": angle_fit_info.get("method_key", "unknown"),
        "synthetic_validation_mean_rmse_rad_s2": angle_fit_info.get("synthetic_validation_mean_rmse_rad_s2", np.nan),
        "monte_carlo_repeats": angle_fit_info.get("monte_carlo_repeats", 0),
        "effective_rolling_radius_px": effective_rolling_radius_px,
        "effective_rolling_radius_m": effective_rolling_radius_px / pixels_per_meter if np.isfinite(effective_rolling_radius_px) else np.nan,
        "effective_to_marker_radius_ratio": effective_rolling_radius_px / marker_radius_mean if marker_radius_mean > 0 and np.isfinite(effective_rolling_radius_px) else np.nan,
        "rolling_displacement_angle_r2": rolling_r2,
        "position_derivative_method": position_fit_info["method"],
        "position_local_window_frames": position_fit_info["window_frames"],
        "position_local_fit_rmse_px_mean": position_fit_info["mean_local_fit_rmse"],
        "angle_derivative_method": angle_fit_info["method"],
        "angle_method_key": angle_fit_info.get("method_key", "unknown"),
        "angle_local_window_frames": angle_fit_info.get("window_frames", np.nan),
        "angle_polynomial_order": angle_fit_info.get("polynomial_order", np.nan),
        "angle_local_fit_rmse_rad_mean": angle_fit_info["mean_local_fit_rmse"],
        "angle_synthetic_validation_note": angle_fit_info.get("selection_note", ""),
    }

    # 품질 진단이 필요한 경우 별도 경고를 기록합니다.
    warnings = []
    if detection_rate < 0.98:
        warnings.append("마커 쌍 검출률이 98% 미만")
    if initial_pair_candidate_count > 1:
        warnings.append("첫 프레임에서 초기 마커 쌍 후보가 여러 개 검출됨(추적 영상에서 초기 선택 확인 필요)")
    if relative_scale_uncertainty <= 0:
        warnings.append("거리 측정 불확도가 0으로 입력되어 길이 환산 불확도가 계산되지 않음")
    if timestamp_source != "CAP_PROP_POS_MSEC":
        warnings.append("프레임 시간 정보가 유효하지 않아 FPS 기반 시간축을 사용함")
    if raw_missing_count > 0:
        warnings.append("추적 누락 프레임이 존재함")
    if marker_radius_cv > MARKER_RADIUS_CV_WARNING:
        warnings.append("중심-가장자리 마커 간격 변동이 2%를 초과하여 투영 왜곡 또는 마커 추적 오차 가능성 확인 필요")
    if np.isfinite(projection_harmonic_amplitude) and projection_harmonic_amplitude > PROJECTION_HARMONIC_WARNING:
        warnings.append("마커 간격에 회전각 2배 주기 변동이 나타나 원형 단면의 비스듬한 투영 가능성 확인 필요")
    radius_ratio = info["effective_to_marker_radius_ratio"]
    if np.isfinite(radius_ratio) and abs(radius_ratio - 1.0) > 0.20:
        warnings.append(
            "이동량/회전각으로 구한 유효 구름 반경과 마커 간격이 다름. "
            "파란 마커가 원기둥 단면의 최외곽(반지름 위치)에 있지 않다면 예상 가능한 차이이며, "
            "미끄럼 판단에는 실제 원기둥 반지름 실측값이 필요함"
        )
    if positive_step_ratio < 0.90:
        warnings.append("이동 방향의 역방향 변동 프레임이 많음")
    info["quality_warnings"] = "; ".join(warnings) if warnings else "없음"

    quality_df = quality_df.iloc[start_index:].copy()
    quality_df["time_from_motion_start_s"] = np.arange(len(quality_df), dtype=float) / fps

    print(
        f"[완료] Trial {trial_number}: {video_path.name} | "
        f"FPS={fps:.3f}, 프레임={len(result)}, 쌍 검출률={detection_rate:.1%}, "
        f"보간={int(np.sum(interpolated_mask))}, "
        f"평균 중심-가장자리 거리={marker_radius_mean:.2f}px"
    )
    if warnings:
        print("  [품질 경고] " + " / ".join(warnings))

    return result, info, quality_df, calibration, angle_method_comparison_df, angle_candidate_series_df


# ============================================================
# 8. 5회 반복 시간축 정렬 및 통계
# ============================================================

def align_and_calculate_statistics(results, infos):
    common_fps = min(float(info["fps"]) for info in infos)
    common_duration = min(float(result["time_s"].iloc[-1]) for result in results)
    if common_duration <= 0:
        raise ValueError("5개 영상의 공통 분석 시간이 0초 이하입니다.")

    common_time = np.arange(0.0, common_duration + 1e-10, 1.0 / common_fps)
    aligned_trials = []
    individual_frames = []

    derivative_variables = {
        "velocity_m_s", "acceleration_m_s2",
        "angular_velocity_rad_s", "angular_acceleration_rad_s2",
    }
    uncertainty_variables = ["angular_acceleration_noise_sd_rad_s2"]

    for idx, result in enumerate(results, start=1):
        aligned = {"time_s": common_time}
        source_time = result["time_s"].to_numpy(dtype=float)
        reliable_source = (~result["derivative_edge_unreliable"].to_numpy(dtype=bool)).astype(float)
        aligned["derivative_reliable"] = np.interp(common_time, source_time, reliable_source) >= 0.999
        for variable in VARIABLES + SCALE_UNCERTAINTY_VARIABLES + uncertainty_variables:
            source_values = result[variable].to_numpy(dtype=float)
            aligned[variable] = np.interp(common_time, source_time, source_values)
        aligned_trials.append(aligned)

        trial_df = pd.DataFrame(aligned)
        trial_df.insert(0, "video", infos[idx - 1]["video"])
        trial_df.insert(0, "trial", idx)
        individual_frames.append(trial_df)

    individual_df = pd.concat(individual_frames, ignore_index=True)
    summary = pd.DataFrame({"time_s": common_time})
    reliable_matrix = np.vstack([trial["derivative_reliable"] for trial in aligned_trials])
    for variable in VARIABLES:
        matrix = np.vstack([trial[variable] for trial in aligned_trials]).astype(float)
        if variable in derivative_variables:
            matrix[~reliable_matrix] = np.nan
        counts = np.sum(np.isfinite(matrix), axis=0)
        means = np.full(matrix.shape[1], np.nan)
        stds = np.full(matrix.shape[1], np.nan)
        for column in range(matrix.shape[1]):
            valid = matrix[:, column][np.isfinite(matrix[:, column])]
            if len(valid) >= 1:
                means[column] = float(np.mean(valid))
            if len(valid) >= 2:
                stds[column] = float(np.std(valid, ddof=1))
        summary[f"{variable}_mean"] = means
        summary[f"{variable}_std"] = stds
        summary[f"{variable}_n"] = counts

    # 공통 보정 거리에서 비롯된 계통 불확도는 반복 측정 표준편차와 분리해 기록합니다.
    for variable in SCALE_UNCERTAINTY_VARIABLES + uncertainty_variables:
        matrix = np.vstack([trial[variable] for trial in aligned_trials]).astype(float)
        summary[f"{variable}_mean"] = np.nanmean(matrix, axis=0)
        summary[f"{variable}_max"] = np.nanmax(matrix, axis=0)

    return individual_df, summary, common_fps, common_duration


# ============================================================
# 9. 미분 창 길이 민감도 분석
# ============================================================

def build_derivative_sensitivity(result, trial_number):
    rows = []
    time_values = result["time_s"].to_numpy(dtype=float)
    position_values = result["position_raw_m"].to_numpy(dtype=float)
    angle_values = result["angle_raw_rad"].to_numpy(dtype=float)

    for window in (7, 9, 11, 13):
        _, velocity, acceleration, _, _ = local_polynomial_differentiate(
            time_values, position_values, window=window, order=LOCAL_POLY_ORDER
        )
        _, angular_velocity, angular_acceleration, _, _ = local_polynomial_differentiate(
            time_values, angle_values, window=window, order=LOCAL_POLY_ORDER
        )
        half = window // 2
        core = slice(half, len(time_values) - half)
        rows.append({
            "trial": trial_number,
            "window_frames": window,
            "window_duration_s": (window - 1) * float(np.median(np.diff(time_values))),
            "edge_unreliable_frames_each_side": half,
            "core_frame_count": max(0, len(time_values) - 2 * half),
            "velocity_start_m_s": float(velocity[0]),
            "velocity_end_m_s": float(velocity[-1]),
            "velocity_mean_m_s": float(np.mean(velocity)),
            "acceleration_mean_m_s2": float(np.mean(acceleration[core])),
            "acceleration_std_m_s2": float(np.std(acceleration[core], ddof=1)) if len(acceleration[core]) > 1 else np.nan,
            "angular_velocity_start_rad_s": float(angular_velocity[0]),
            "angular_velocity_end_rad_s": float(angular_velocity[-1]),
            "angular_velocity_mean_rad_s": float(np.mean(angular_velocity)),
            "angular_acceleration_mean_rad_s2": float(np.mean(angular_acceleration[core])),
            "angular_acceleration_std_rad_s2": float(np.std(angular_acceleration[core], ddof=1)) if len(angular_acceleration[core]) > 1 else np.nan,
            "is_default_window": bool(window == LOCAL_POLY_WINDOW),
        })
    return rows


# ============================================================
# 10. 그래프 및 결과 저장
# ============================================================

def save_graphs(summary, output_dir):
    graph_settings = [
        ("position_m", "Position", "Position (m)", "position_mean_std.png"),
        ("velocity_m_s", "Velocity", "Velocity (m/s)", "velocity_mean_std.png"),
        ("acceleration_m_s2", "Acceleration", "Acceleration (m/s²)", "acceleration_mean_std.png"),
        ("angle_rad", "Rotation angle", "Angle (rad)", "angle_mean_std.png"),
        ("angular_velocity_rad_s", "Angular velocity", "Angular velocity (rad/s)", "angular_velocity_mean_std.png"),
        ("angular_acceleration_rad_s2", "Angular acceleration", "Angular acceleration (rad/s²)", "angular_acceleration_mean_std.png"),
    ]

    for variable, title, ylabel, filename in graph_settings:
        time = summary["time_s"].to_numpy()
        mean = summary[f"{variable}_mean"].to_numpy()
        std = summary[f"{variable}_std"].to_numpy()
        plt.figure(figsize=(9, 5))
        plt.plot(time, mean, label="Mean", linewidth=2)
        plt.fill_between(time, mean - std, mean + std, alpha=0.2, label="Mean ± 1 SD")
        plt.xlabel("Time (s)")
        plt.ylabel(ylabel)
        plt.title(f"{title}: 5-trial mean and standard deviation")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_dir / filename, dpi=200)
        if SHOW_GRAPHS:
            plt.show()
        plt.close()


def save_outputs(individual_df, summary, infos, quality_frames, sensitivity_rows, angle_method_frames, angle_candidate_frames, output_dir, calibrations, common_fps, common_duration):
    individual_path = output_dir / "individual_results.csv"
    summary_path = output_dir / "summary_results.csv"
    info_path = output_dir / "trial_info.csv"
    quality_path = output_dir / "tracking_quality.csv"
    sensitivity_path = output_dir / "derivative_sensitivity.csv"
    angle_methods_path = output_dir / "angle_method_comparison.csv"
    angle_candidates_path = output_dir / "angle_derivative_candidates.csv"

    individual_df.to_csv(individual_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(infos).to_csv(info_path, index=False, encoding="utf-8-sig")
    pd.concat(quality_frames, ignore_index=True).to_csv(quality_path, index=False, encoding="utf-8-sig")
    pd.DataFrame(sensitivity_rows).to_csv(sensitivity_path, index=False, encoding="utf-8-sig")
    pd.concat(angle_method_frames, ignore_index=True).to_csv(angle_methods_path, index=False, encoding="utf-8-sig")
    pd.concat(angle_candidate_frames, ignore_index=True).to_csv(angle_candidates_path, index=False, encoding="utf-8-sig")

    metadata = [
        "Rolling Motion Analysis v2.2 결과 정보",
        f"공통 분석 FPS: {common_fps:.6f}",
        f"공통 분석 시간: {common_duration:.6f} s",
        f"보정 방식: {calibrations[0].get('calibration_mode', CALIBRATION_MODE)}",
        f"보정 거리: {calibrations[0]['real_distance_mm']:.3f} mm",
        f"보정 거리 측정 불확도: ±{calibrations[0].get('real_distance_uncertainty_mm', 0.0):.3f} mm",
        f"상대 길이 환산 불확도: {100.0 * calibrations[0].get('relative_scale_uncertainty', 0.0):.4f} %",
        f"보정 픽셀 거리: {calibrations[0]['pixel_distance']:.3f} px",
        f"보정값: {calibrations[0]['pixels_per_meter']:.6f} px/m",
        f"보정 방향 단위벡터: ({calibrations[0]['unit_vector'][0]:.8f}, {calibrations[0]['unit_vector'][1]:.8f})",
        "각가속도: 2차/3차 국소 다항식 및 smoothing spline 후보를 합성 데이터 RMSE와 실제 데이터 Monte Carlo 민감도로 비교",
        f"각도 국소 다항식 창 길이 후보: {ANGLE_WINDOWS_FRAMES} frames",
        f"각도 국소 다항식 차수 후보: {ANGLE_POLY_ORDERS}",
        f"스플라인 평활 인자 후보: {SPLINE_SMOOTHING_FACTORS}",
        f"방법 안정성 비교 반복 횟수: {METHOD_STABILITY_REPEATS}",
        "Savitzky-Golay 미분은 균일 시간 간격의 국소 다항식 미분과 동일 계열이므로 별도 중복 후보로 넣지 않음",
        "각가속도 잡음 불확도는 각도 고주파 잡음 근사값에 대한 Monte Carlo 전파이며, 투영 왜곡·색상 중심 편향 등 계통오차는 포함하지 않음",
        "카메라가 원기둥 원형 단면을 정면으로 바라보는지 여부는 영상 전체 형상과 촬영 방향을 별도로 확인해야 하며, 마커 간격 분석만으로 확정할 수 없음",
        f"마커 쌍 거리 허용비: {PAIR_RADIUS_MIN_RATIO:.2f} ~ {PAIR_RADIUS_MAX_RATIO:.2f}",
        f"최대 연속 보간 프레임: {MAX_INTERPOLATE_GAP}",
        f"카메라 보정 영상별 수행: {CALIBRATE_EACH_VIDEO}",
        "표준편차: 5회 반복 측정의 표본 표준편차(ddof=1)",
        "회전각: 영상 평면에서 빨간 중심 마커-파란 표면 마커 벡터로 측정. 파란 마커가 원기둥 단면의 최외곽에 있을 필요는 없으며, 각도 추적에는 고정된 반지름 방향이면 충분",
        "유효 구름 반경은 위치-회전각 회귀 기울기의 절댓값이며, 실제 원기둥 반지름 실측값과 비교해야 무미끄럼 조건을 검증할 수 있음",
        "시간: 유효한 CAP_PROP_POS_MSEC 프레임 타임스탬프를 우선 사용하고, 실패 시 프레임 번호/FPS로 대체",
        "거리 불확도는 보정 이동 거리의 상대 불확도를 위치·속도·가속도에 1차 전파한 값이며, 영상 추적 오차는 포함하지 않음",
        "미분 창 양끝 및 보간 프레임 주변은 미분 신뢰도 낮음으로 표시하고 5회 미분 통계에서 제외",
        "전체 구간 2차식 미분을 사용하지 않음. 각가속도 후보별 합성 검증 결과를 함께 저장",
        "known_travel_distance 모드에서는 첫 영상의 운동 시작~마지막 프레임 이동 거리가 입력한 실제 거리와 같다고 가정",
    ]
    (output_dir / "analysis_info.txt").write_text("\n".join(metadata), encoding="utf-8")

    save_graphs(summary, output_dir)
    return individual_path, summary_path, info_path, quality_path, sensitivity_path, angle_methods_path, angle_candidates_path


# ============================================================
# 10. 실행
# ============================================================

def main():
    root = create_hidden_root()
    try:
        video_paths = select_videos(root)
        output_dir = select_output_folder(root)
        real_distance_mm, distance_uncertainty_mm = ask_calibration_distance_mm(root)

        results = []
        infos = []
        quality_frames = []
        sensitivity_rows = []
        angle_method_frames = []
        angle_candidate_frames = []
        calibrations = []
        shared_calibration = None

        if CALIBRATION_MODE not in ("known_travel_distance", "two_reference_points"):
            raise ValueError("CALIBRATION_MODE는 'known_travel_distance' 또는 'two_reference_points'여야 합니다.")

        for trial_number, video_path in enumerate(video_paths, start=1):
            if CALIBRATION_MODE == "two_reference_points":
                if CALIBRATE_EACH_VIDEO or shared_calibration is None:
                    calibration = calibrate_video(video_path, real_distance_mm, trial_number)
                    if not CALIBRATE_EACH_VIDEO:
                        shared_calibration = calibration
                else:
                    calibration = shared_calibration
            else:
                # 첫 영상에서만 실제 이동거리로 픽셀 환산값을 계산하고, 고정 카메라 조건에서 재사용합니다.
                calibration = None if (CALIBRATE_EACH_VIDEO or shared_calibration is None) else shared_calibration

            result, info, quality_df, used_calibration, angle_method_df, angle_candidate_df = analyze_one_video(
                video_path,
                calibration,
                output_dir,
                trial_number,
                real_distance_mm=real_distance_mm,
                distance_uncertainty_mm=distance_uncertainty_mm,
            )
            if CALIBRATION_MODE == "known_travel_distance" and (CALIBRATE_EACH_VIDEO or shared_calibration is None):
                shared_calibration = used_calibration
            calibrations.append(used_calibration)
            results.append(result)
            infos.append(info)
            quality_frames.append(quality_df)
            angle_method_df.insert(0, "trial", trial_number)
            angle_method_frames.append(angle_method_df)
            angle_candidate_df.insert(0, "trial", trial_number)
            angle_candidate_frames.append(angle_candidate_df)
            sensitivity_rows.extend(build_derivative_sensitivity(result, trial_number))

        individual_df, summary, common_fps, common_duration = align_and_calculate_statistics(results, infos)
        paths = save_outputs(
            individual_df,
            summary,
            infos,
            quality_frames,
            sensitivity_rows,
            angle_method_frames,
            angle_candidate_frames,
            output_dir,
            calibrations,
            common_fps,
            common_duration,
        )
        individual_path, summary_path, info_path, quality_path, sensitivity_path, angle_methods_path, angle_candidates_path = paths

        message = (
            "Rolling Motion Analysis v2.2 분석 완료\n\n"
            f"개별 결과: {individual_path}\n"
            f"5회 평균·표준편차: {summary_path}\n"
            f"영상별 진단: {info_path}\n"
            f"프레임별 추적 품질: {quality_path}\n"
            f"미분 창 길이 비교: {sensitivity_path}\n"
            f"각가속도 방법 비교: {angle_methods_path}\n"
            f"각가속도 시계열 후보: {angle_candidates_path}\n\n"
            f"공통 분석 시간: {common_duration:.3f}초\n"
            f"공통 분석 FPS: {common_fps:.3f}\n\n"
            f"저장 폴더: {output_dir}"
        )
        print("\n" + message)
        messagebox.showinfo("분석 완료", message, parent=root)
    except Exception as error:
        print(f"\n[오류] {error}")
        try:
            messagebox.showerror("분석 중 오류", str(error), parent=root)
        except Exception:
            pass
        raise
    finally:
        root.destroy()


if __name__ == "__main__":
    main()
