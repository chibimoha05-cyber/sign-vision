"""OpenCV overlay and diagnostic HUD renderer for SignVision tracking outputs.

Decouples visualization from `SignHandTracker` inference so headless edge/robot
deployments never pay rendering overhead while desktop tools stay crisp.
"""

from __future__ import annotations

from typing import List, Tuple
import cv2
import numpy as np

from sign_vision.face import CONTACT_THRESHOLD, FACE_KEY_LOCAL_INDICES, NEAR_THRESHOLD
from sign_vision.kinematics import (
    FINGER_NAMES,
    INDEX_MCP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_TIP,
    RING_MCP,
    RING_TIP,
)
from sign_vision.schema import LANDMARK_COUNT, FrameTrackingResult

HAND_CONNECTIONS: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

_HAND_POLYLINE_CHAINS: Tuple[Tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4),
    (0, 5, 6, 7, 8),
    (5, 9, 10, 11, 12),
    (9, 13, 14, 15, 16),
    (13, 17, 18, 19, 20),
    (0, 17),
)

_FACE_POLYLINE_CHAINS: Tuple[Tuple[int, ...], ...] = (
    # Forehead hairline arc & midline
    (8, 6, 4, 2, 0, 3, 5, 7, 9),
    (0, 1, 11),
    # Right & left eyebrows
    (12, 13, 14, 15, 16),
    (17, 18, 19, 20, 21),
    # Right & left eye contours
    (22, 23, 24, 25, 22),
    (27, 28, 29, 30, 27),
    # Nose bridge & nostrils
    (10, 32, 33, 34, 35),
    (38, 36, 35, 37, 39),
    # Mouth contour
    (42, 44, 40, 45, 43, 47, 41, 46, 42),
    # Jawline & ear outline
    (60, 58, 56, 54, 52, 50, 48, 51, 53, 55, 57, 59, 61),
    (48, 49),
)

_HAND_COLORS = {
    "Left": {"bone": (255, 210, 0), "joint": (255, 255, 100), "wrist": (200, 255, 0), "text": (255, 220, 50)},
    "Right": {"bone": (40, 140, 255), "joint": (100, 180, 255), "wrist": (0, 120, 255), "text": (60, 160, 255)},
    "Coasting": {"bone": (0, 220, 255), "joint": (100, 240, 255), "wrist": (0, 200, 255), "text": (0, 230, 255)},
}


def fill_translucent_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color_bgr: Tuple[int, int, int],
    alpha: float,
) -> None:
    """Blend a translucent rectangle onto its ROI slice in place."""
    h, w = img.shape[:2]
    rx1, ry1 = max(0, int(x1)), max(0, int(y1))
    rx2, ry2 = min(w, int(x2)), min(h, int(y2))
    if rx2 <= rx1 or ry2 <= ry1:
        return
    roi = img[ry1:ry2, rx1:rx2]
    inv = 1.0 - float(alpha)
    a = float(alpha)
    cv2.convertScaleAbs(roi, dst=roi, alpha=inv, beta=0.0)
    if color_bgr != (0, 0, 0):
        add_bgr = np.array(
            [int(round(color_bgr[0] * a)), int(round(color_bgr[1] * a)), int(round(color_bgr[2] * a))],
            dtype=np.uint8,
        )
        cv2.add(roi, add_bgr, dst=roi)


def draw_tracking_overlays(
    frame_bgr: np.ndarray,
    result: FrameTrackingResult,
    *,
    draw_hud: bool = True,
    camera_fps: float = 0.0,
    draw_kinematics: bool = True,
    show_face: bool = True,
    show_hands: bool = True,
    in_place: bool = False,
    filter_name: str = "ONE_EURO",
    backend_label: str = "MP-AUTO",
    face_tracking_enabled: bool = True,
) -> np.ndarray:
    """Renders skeletal hand landmarks, selective face context, proximity tethers, and HUD."""
    annotated = frame_bgr if in_place else frame_bgr.copy()
    h, w = annotated.shape[:2]

    if show_face and result.face is not None:
        axis_col = (145, 190, 185)
        if result.face.has_full_mesh and result.face.mesh_pixel_landmarks is not None:
            mpts = result.face.mesh_pixel_landmarks
            face_polys = [mpts[list(chain)] for chain in _FACE_POLYLINE_CHAINS]
            cv2.polylines(annotated, face_polys, False, axis_col, 1, cv2.LINE_AA)

            for idx_m in FACE_KEY_LOCAL_INDICES:
                pt = (int(mpts[idx_m, 0]), int(mpts[idx_m, 1]))
                fill = (0, 230, 255) if idx_m == 34 else (195, 238, 150)
                cv2.circle(annotated, pt, 2, fill, -1, cv2.LINE_AA)
        else:
            fpts = result.face.pixel_anchors
            midline_pairs = ((0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (6, 2), (2, 7))
            for a_idx, b_idx in midline_pairs:
                p1 = (int(fpts[a_idx, 0]), int(fpts[a_idx, 1]))
                p2 = (int(fpts[b_idx, 0]), int(fpts[b_idx, 1]))
                cv2.line(annotated, p1, p2, axis_col, 1, cv2.LINE_AA)

            for idx_a in range(len(fpts)):
                pt = (int(fpts[idx_a, 0]), int(fpts[idx_a, 1]))
                r_dot = 4 if idx_a == 2 else 3
                fill = (0, 230, 255) if idx_a == 2 else (190, 235, 130)
                cv2.circle(annotated, pt, r_dot, fill, -1, cv2.LINE_AA)

        for rel in (result.left_face_relation, result.right_face_relation):
            # Proximity-gated: only activate & draw face binding on actual approach (NEAR or CONTACT)
            if rel is None or rel.proximity_tier == "away" or rel.closest_distance > NEAR_THRESHOLD:
                continue
            is_contact = rel.proximity_tier == "contact" or rel.closest_distance <= CONTACT_THRESHOLD
            tether_col = (60, 245, 120) if is_contact else (0, 210, 255)
            thickness = 2 if is_contact else 1
            hp = rel.closest_hand_point_px
            fp = rel.closest_face_point_px
            cv2.line(annotated, hp, fp, tether_col, thickness, cv2.LINE_AA)
            cv2.circle(annotated, hp, 4, tether_col, -1, cv2.LINE_AA)
            cv2.circle(annotated, fp, 5, tether_col, -1, cv2.LINE_AA)

            mx = int((hp[0] + fp[0]) * 0.5)
            my = max(18, int((hp[1] + fp[1]) * 0.5) - 6)
            tier_tag = "TOUCH" if is_contact else "NEAR"
            zone_tag = rel.closest_zone.upper() if rel.closest_zone != "away" else "FACE"
            badge = f"{rel.handedness[0]}->{zone_tag} [{tier_tag}] {rel.closest_distance:.2f}"
            cv2.putText(annotated, badge, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (10, 10, 10), 3, cv2.LINE_AA)
            cv2.putText(annotated, badge, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.38, tether_col, 1, cv2.LINE_AA)

    for hand_data in ((result.left_hand, result.right_hand) if show_hands else ()):
        if hand_data is None:
            continue

        pal = _HAND_COLORS["Coasting"] if hand_data.is_coasting else _HAND_COLORS[hand_data.handedness]
        pts = hand_data.pixel_landmarks

        line_thickness = 1 if hand_data.is_coasting else 2
        hand_polys = [pts[list(chain)] for chain in _HAND_POLYLINE_CHAINS]
        cv2.polylines(annotated, hand_polys, False, pal["bone"], line_thickness, cv2.LINE_AA)

        if draw_kinematics:
            mcp_indices = (INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
            tip_indices = (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
            for m_idx, t_idx in zip(mcp_indices, tip_indices):
                p_mcp = (int(pts[m_idx, 0]), int(pts[m_idx, 1]))
                p_tip = (int(pts[t_idx, 0]), int(pts[t_idx, 1]))
                p_ext = (p_tip[0] + int((p_tip[0] - p_mcp[0]) * 0.35), p_tip[1] + int((p_tip[1] - p_mcp[1]) * 0.35))
                cv2.line(annotated, p_tip, p_ext, (0, 255, 200), 1, cv2.LINE_AA)
                cv2.circle(annotated, p_ext, 2, (0, 255, 200), -1, cv2.LINE_AA)

        for i in range(LANDMARK_COUNT):
            pt = (int(pts[i, 0]), int(pts[i, 1]))
            radius = 5 if i == 0 else 3
            c = pal["wrist"] if i == 0 else pal["joint"]
            cv2.circle(annotated, pt, radius, c, -1, cv2.LINE_AA)

        x_min, y_min, x_max, y_max = hand_data.bounding_box
        cv2.rectangle(annotated, (x_min, y_min), (x_max, y_max), pal["bone"], 1, cv2.LINE_AA)

        accent_len = max(8, min(20, (x_max - x_min) // 5))
        for cx, cy in ((x_min, y_min), (x_max, y_min), (x_min, y_max), (x_max, y_max)):
            dx = accent_len if cx == x_min else -accent_len
            dy = accent_len if cy == y_min else -accent_len
            cv2.line(annotated, (cx, cy), (cx + dx, cy), pal["text"], 2, cv2.LINE_AA)
            cv2.line(annotated, (cx, cy), (cx, cy + dy), pal["text"], 2, cv2.LINE_AA)

        state_tag = "[COASTING]" if hand_data.is_coasting else f"{int(hand_data.confidence * 100)}%"
        label_text = f"{hand_data.handedness} {state_tag}"
        label_y = max(20, y_min - 6)
        cv2.putText(annotated, label_text, (x_min, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (10, 10, 10), 3, cv2.LINE_AA)
        cv2.putText(annotated, label_text, (x_min, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, pal["text"], 1, cv2.LINE_AA)

    if draw_hud:
        hud_bg_w, hud_bg_h = 350, 88
        fill_translucent_rect(annotated, 12, 12, 12 + hud_bg_w, 12 + hud_bg_h, (15, 18, 22), 0.85)
        cv2.rectangle(annotated, (12, 12), (12 + hud_bg_w, 12 + hud_bg_h), (60, 70, 85), 1, cv2.LINE_AA)

        cam_str = f" | Cam: {camera_fps:4.1f} FPS" if camera_fps > 0 else ""
        txt_lat = f"SignVision | {result.inference_latency_ms:4.1f}ms{cam_str}"
        cv2.putText(annotated, txt_lat, (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 240, 200), 1, cv2.LINE_AA)

        l_tag = "L:COASTING" if (result.left_hand and result.left_hand.is_coasting) else ("L:LOCKED" if result.left_hand else "L:--")
        r_tag = "R:COASTING" if (result.right_hand and result.right_hand.is_coasting) else ("R:LOCKED" if result.right_hand else "R:--")
        l_col = (0, 220, 255) if (result.left_hand and result.left_hand.is_coasting) else ((255, 210, 0) if result.left_hand else (120, 130, 140))
        r_col = (0, 220, 255) if (result.right_hand and result.right_hand.is_coasting) else ((40, 140, 255) if result.right_hand else (120, 130, 140))

        cv2.putText(annotated, l_tag, (22, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.44, l_col, 1, cv2.LINE_AA)
        cv2.putText(annotated, r_tag, (160, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.44, r_col, 1, cv2.LINE_AA)

        face_tag = "ON" if (face_tracking_enabled and result.face is not None) else ("WAIT" if face_tracking_enabled else "OFF")
        rel_active = result.right_face_relation or result.left_face_relation
        zone_hint = f" | Z:{rel_active.closest_zone.upper()}" if (rel_active is not None and rel_active.closest_zone != "away") else ""
        txt_status = f"Eng:{backend_label} | Filt:{filter_name} | Face:{face_tag}{zone_hint}"
        cv2.putText(annotated, txt_status, (22, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (180, 190, 200), 1, cv2.LINE_AA)

    if draw_kinematics and show_face and result.face is not None:
        nmm = result.face.non_manual_markers
        nmm_w, nmm_h = 320, 24
        nx = max(12, w - nmm_w - 12)
        ny = max(12, h - 135 - nmm_h - 18) if result.has_any_hand else max(12, h - nmm_h - 12)
        fill_translucent_rect(annotated, nx, ny, nx + nmm_w, ny + nmm_h, (12, 15, 20), 0.86)
        cv2.rectangle(annotated, (nx, ny), (nx + nmm_w, ny + nmm_h), (120, 180, 200), 1, cv2.LINE_AA)
        nmm_txt = f"NMM | BROW:{nmm[0]:.2f} MOUTH:{nmm[2]:.2f} YAW:{nmm[4]:+.2f} P:{nmm[5]:+.2f}"
        cv2.putText(annotated, nmm_txt, (nx + 8, ny + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (190, 235, 160), 1, cv2.LINE_AA)

    if draw_kinematics and result.has_any_hand:
        active_hand = result.right_hand if result.right_hand is not None else result.left_hand
        if active_hand is not None and active_hand.finger_curls is not None:
            panel_w, panel_h = 320, 135
            px = max(12, w - panel_w - 12)
            py = max(12, h - panel_h - 12)

            fill_translucent_rect(annotated, px, py, px + panel_w, py + panel_h, (12, 15, 20), 0.88)
            cv2.rectangle(annotated, (px, py), (px + panel_w, py + panel_h), (0, 200, 160), 1, cv2.LINE_AA)

            g_name = active_hand.confirmed_gesture.upper()
            g_st = active_hand.gesture_state
            hdr_title = f"{active_hand.handedness.upper()}: {g_name} [{g_st}] | M:{active_hand.binary_mask:02d} | T:{active_hand.tilt_angle_deg:+.0f}"
            cv2.putText(annotated, hdr_title, (px + 10, py + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 240, 200), 1, cv2.LINE_AA)

            for f_idx, name in enumerate(FINGER_NAMES):
                curl = float(active_hand.finger_curls[f_idx])
                if curl >= 0.65:
                    state_str = "EXTENDED"
                    state_col = (50, 220, 100)
                elif curl <= 0.35:
                    state_str = "CURLED"
                    state_col = (40, 120, 255)
                else:
                    state_str = "PARTIAL"
                    state_col = (0, 220, 255)

                bar_w = 70
                bar_filled = int(round(curl * bar_w))
                bx = px + 80
                by = py + 30 + f_idx * 20

                cv2.putText(annotated, f"{name[:3].upper()}:", (px + 10, by + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 210, 220), 1, cv2.LINE_AA)
                cv2.rectangle(annotated, (bx, by + 2), (bx + bar_w, by + 12), (50, 60, 70), -1)
                if bar_filled > 0:
                    cv2.rectangle(annotated, (bx, by + 2), (bx + bar_filled, by + 12), state_col, -1)
                cv2.rectangle(annotated, (bx, by + 2), (bx + bar_w, by + 12), (100, 110, 120), 1)

                desc = f"{int(curl * 100):3d}% ({state_str})"
                cv2.putText(annotated, desc, (bx + bar_w + 8, by + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, state_col, 1, cv2.LINE_AA)

    return annotated
