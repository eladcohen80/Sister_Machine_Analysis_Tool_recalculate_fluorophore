import os
import numpy as np
import tifffile as tiff
import cv2
import csv
import copy
from skimage.measure import regionprops
import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageDraw, ImageFont
import ctypes
import platform

PIXEL_TO_MICRON = 1 / 16
CONFIG = {
    "contour_thickness": 1,
    "two_point_anchor_radius": 2,
    "two_point_roi_scale": 2.2,
    "two_point_refine_expand_iters": 2,
    "two_point_refine_shrink_iters": 1,
    "two_point_longitudinal_pad_px": 0.0,
}

def set_window_icon(window_title, icon_path):
    """Set window icon on Windows using ctypes (Windows only)"""
    if platform.system() != "Windows" or not os.path.exists(icon_path):
        return
    try:
        hwnd = ctypes.windll.user32.FindWindowW(None, window_title)
        if hwnd:
            icon_handle = ctypes.windll.user32.LoadImageW(
                None, icon_path, 1, 32, 32, 0x00000010
            )
            if icon_handle:
                ctypes.windll.user32.SendMessageW(hwnd, 0x0080, 1, icon_handle)
                ctypes.windll.user32.SendMessageW(hwnd, 0x0080, 0, icon_handle)
    except Exception as e:
        print(f"Could not set window icon: {e}")

# משתנים גלובליים לניהול המצבים, העכבר וה-Undo
mouse_clicks = []
is_drawing = False
drawing_points = []
current_mode = "view"
edit_add_mode = "cellpose"
two_point_anchor = None
frame_histories = {}  # מחסנית היסטוריה יציבה לכל פריים בנפרד למניעת דריסת Undo
current_original_width = None
current_original_image_height = None
current_display_width = None
current_display_image_height = None
panel_height = 290

def select_file_via_gui():
    root = tk.Tk()
    root.withdraw()

    file_path = filedialog.askopenfilename(
        title="Select a file to edit",
        filetypes=[
            ("NPY files", "*_segmentation_data.npy")
        ]
    )

    root.destroy()
    return file_path

def get_cell_metrics(mask):
    """מחשב אורך, היקף וסגלגלות של המסכה"""
    props = regionprops(mask.astype(int))
    if not props: return 0, 0, 1.0
    prop = props[0]
    length = prop.major_axis_length
    perimeter = prop.perimeter
    area = prop.area
    circularity = (4 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0
    return length, perimeter, circularity

def ensure_cell_metrics(cell, frame):
    """Ensure the cell dict includes area and intensity derived from its mask."""
    mask = cell.get("mask")
    if mask is None:
        return cell
    if "area" not in cell or cell["area"] is None:
        cell["area"] = int(np.sum(mask))
    if "intensity" not in cell or cell["intensity"] is None:
        if np.any(mask):
            cell["intensity"] = float(np.mean(frame[mask > 0]))
        else:
            cell["intensity"] = 0.0
    return cell

def build_frame_result(frame_idx, frame, chosen):
    """Build result data for a frame from its current chosen cells."""
    frame_res = {"Frame": frame_idx, "Left": None, "Right": None}
    for i, cell in enumerate(chosen):
        side = "Left" if i == 0 else "Right"
        cell = ensure_cell_metrics(cell, frame)
        length_px, perimeter_px, circularity = get_cell_metrics(cell["mask"])
        frame_res[side] = {
            "Length_Microns": length_px * PIXEL_TO_MICRON,
            "Perimeter_Microns": perimeter_px * PIXEL_TO_MICRON,
            "Circularity": circularity,
            "Area_Pixels": cell["area"],
            "Mean_Intensity": cell["intensity"],
            "Center_X": cell["cx"],
            "Center_Y": cell["cy"]
        }
    return frame_res

def render_frame_state(frame_idx, frame, chosen):
    annotated = cv2.cvtColor(cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for i, cell in enumerate(chosen):
        side = "Left" if i == 0 else "Right"
        color = (0, 255, 0) if side == "Left" else (0, 0, 255)
        draw_cell_outline(annotated, cell["mask"], color)
    return annotated, build_frame_result(frame_idx, frame, chosen)

def draw_cell_outline(annotated, mask, color):
    """מצייר את קווי המתאר של התא על התמונה הנסיונית"""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return
    cv2.drawContours(annotated, contours, -1, color, CONFIG["contour_thickness"], lineType=cv2.LINE_8)

def estimate_cell_radius(reference_cells, fallback_length):
    radii = []
    for cell in reference_cells:
        mask = cell.get("mask")
        if mask is None:
            continue
        props = regionprops(mask.astype(int))
        if not props:
            continue
        minor_axis = float(props[0].minor_axis_length)
        if minor_axis > 0:
            radii.append(minor_axis / 2.0)

    if radii:
        radius = float(np.median(radii))
    else:
        radius = max(5.0, fallback_length * 0.22)

    return int(max(4.0, min(radius, max(10.0, fallback_length * 0.45))))

def build_capsule_mask(frame_shape, p1, p2, radius):
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.line(mask, (x1, y1), (x2, y2), 1, thickness=max(2, 2 * int(radius)))
    cv2.circle(mask, (x1, y1), int(radius), 1, -1)
    cv2.circle(mask, (x2, y2), int(radius), 1, -1)
    return mask

def compute_edge_map_from_frame(frame_u8):
    blurred = cv2.GaussianBlur(frame_u8, (5, 5), 0)
    grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(grad_x, grad_y)

def edge_guided_refine(mask, edge_map, max_expand, max_shrink):
    refined = mask.astype(np.uint8).copy()
    kernel = np.ones((3, 3), dtype=np.uint8)

    for _ in range(max(0, int(max_expand))):
        inner_boundary = refined - cv2.erode(refined, kernel, iterations=1)
        outer_boundary = cv2.dilate(refined, kernel, iterations=1) - refined
        if not np.any(outer_boundary):
            break

        inner_score = float(np.mean(edge_map[inner_boundary > 0])) if np.any(inner_boundary) else 0.0
        outer_score = float(np.mean(edge_map[outer_boundary > 0])) if np.any(outer_boundary) else 0.0
        if outer_score >= (inner_score + 1.5):
            refined = cv2.dilate(refined, kernel, iterations=1)
        else:
            break

    for _ in range(max(0, int(max_shrink))):
        eroded = cv2.erode(refined, kernel, iterations=1)
        if not np.any(eroded):
            break

        current_boundary = refined - eroded
        inner_candidate_boundary = eroded - cv2.erode(eroded, kernel, iterations=1)
        current_score = float(np.mean(edge_map[current_boundary > 0])) if np.any(current_boundary) else 0.0
        inner_score = float(np.mean(edge_map[inner_candidate_boundary > 0])) if np.any(inner_candidate_boundary) else 0.0
        if inner_score >= (current_score + 2.0):
            refined = eroded
        else:
            break

    return refined.astype(np.uint8)

def constrain_mask_between_points(mask, p1, p2, longitudinal_pad_px=0.0):
    constrained = mask.astype(np.uint8).copy()
    if not np.any(constrained):
        return constrained

    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    vx, vy = x2 - x1, y2 - y1
    axis_len = float(np.hypot(vx, vy))
    if axis_len < 1e-6:
        return constrained

    ux, uy = vx / axis_len, vy / axis_len
    ys, xs = np.where(constrained > 0)
    proj = (xs - x1) * ux + (ys - y1) * uy
    pad = max(0.0, float(longitudinal_pad_px))
    keep = (proj >= -pad) & (proj <= axis_len + pad)

    clipped = np.zeros_like(constrained, dtype=np.uint8)
    clipped[ys[keep], xs[keep]] = 1
    return clipped

def enforce_rounded_endcaps(mask, p1, p2, radius):
    rounded = mask.astype(np.uint8).copy()
    if not np.any(rounded):
        return rounded

    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    vx, vy = x2 - x1, y2 - y1
    axis_len = float(np.hypot(vx, vy))
    if axis_len < 1e-6:
        return rounded

    u = np.array([vx / axis_len, vy / axis_len], dtype=np.float32)
    r = max(2.0, float(radius))

    # Shift endcap centers inward so the clicked points stay exact tip locations.
    c1 = np.array([x1, y1], dtype=np.float32) + u * r
    c2 = np.array([x2, y2], dtype=np.float32) - u * r

    cap_mask = np.zeros_like(rounded, dtype=np.uint8)
    cv2.circle(cap_mask, (int(round(c1[0])), int(round(c1[1]))), int(round(r)), 1, -1)
    cv2.circle(cap_mask, (int(round(c2[0])), int(round(c2[1]))), int(round(r)), 1, -1)

    # Keep only cap pixels that are inside the marked longitudinal interval.
    cap_mask = constrain_mask_between_points(cap_mask, p1, p2, longitudinal_pad_px=0.0)

    # Replace endpoint neighborhoods with clean circular caps to avoid "nub" artifacts.
    h, w = rounded.shape
    yy, xx = np.indices((h, w), dtype=np.float32)
    proj = (xx - x1) * u[0] + (yy - y1) * u[1]
    tip_zone = max(2.0, 1.25 * r)
    top_zone = proj <= tip_zone
    bottom_zone = proj >= (axis_len - tip_zone)
    endpoint_zone = top_zone | bottom_zone

    rounded[endpoint_zone] = 0
    rounded[(cap_mask > 0) & endpoint_zone] = 1
    rounded = cv2.morphologyEx(
        rounded,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
    )
    return rounded.astype(np.uint8)

def create_cell_from_two_points(frame, p1, p2, reference_cells):
    x1, y1 = int(p1[0]), int(p1[1])
    x2, y2 = int(p2[0]), int(p2[1])
    length = float(np.hypot(x2 - x1, y2 - y1))
    if length < 8.0:
        return None

    radius = estimate_cell_radius(reference_cells, length)
    base_mask = build_capsule_mask(frame.shape, (x1, y1), (x2, y2), radius)
    roi_radius = int(max(radius + 4, radius * float(CONFIG["two_point_roi_scale"])))
    roi_mask = build_capsule_mask(frame.shape, (x1, y1), (x2, y2), roi_radius)

    frame_u8 = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blurred = cv2.GaussianBlur(frame_u8, (5, 5), 0)

    roi_values = blurred[roi_mask > 0]
    seed_values = blurred[base_mask > 0]
    if roi_values.size == 0 or seed_values.size == 0:
        return None

    otsu_thresh, _ = cv2.threshold(
        roi_values.reshape(-1, 1),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    seed_low = float(np.percentile(seed_values, 20))
    threshold_value = int(max(0, min(255, 0.6 * seed_low + 0.4 * otsu_thresh)))

    binary = ((blurred >= threshold_value) & (roi_mask > 0)).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    n_labels, labels = cv2.connectedComponents(binary)
    custom_mask = np.zeros_like(binary)
    best_overlap = 0
    for label_idx in range(1, n_labels):
        comp = (labels == label_idx).astype(np.uint8)
        overlap = int(np.sum(comp * base_mask))
        if overlap > best_overlap:
            best_overlap = overlap
            custom_mask = comp

    if not np.any(custom_mask):
        custom_mask = base_mask.copy()

    edge_map = compute_edge_map_from_frame(frame_u8)
    custom_mask = edge_guided_refine(
        custom_mask,
        edge_map,
        CONFIG["two_point_refine_expand_iters"],
        CONFIG["two_point_refine_shrink_iters"],
    )

    custom_mask = cv2.morphologyEx(custom_mask, cv2.MORPH_CLOSE, kernel)
    custom_mask = cv2.morphologyEx(custom_mask, cv2.MORPH_OPEN, kernel)
    custom_mask = constrain_mask_between_points(
        custom_mask,
        (x1, y1),
        (x2, y2),
        CONFIG["two_point_longitudinal_pad_px"],
    )
    custom_mask = enforce_rounded_endcaps(custom_mask, (x1, y1), (x2, y2), radius)
    custom_mask = cv2.morphologyEx(custom_mask, cv2.MORPH_CLOSE, kernel)

    if not np.any(custom_mask):
        return None

    M = cv2.moments(custom_mask)
    if M["m00"] == 0:
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
    else:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])

    return {
        "mask": custom_mask,
        "cx": cx,
        "cy": cy,
        "area": int(np.sum(custom_mask)),
        "type": "custom"
    }

def smooth_mask_by_contour(mask, frame, forbidden_mask=None, smooth_window=9, evolve_iters=6):
    """Refine mask using local fluorescence + edge evidence (not pure geometric rounding)."""
    mask_u8 = mask.astype(np.uint8)
    if not np.any(mask_u8):
        return mask_u8

    ys, xs = np.where(mask_u8 > 0)
    y0, y1 = int(np.min(ys)), int(np.max(ys))
    x0, x1 = int(np.min(xs)), int(np.max(xs))

    box_h = y1 - y0 + 1
    box_w = x1 - x0 + 1
    margin = int(max(6, 0.35 * max(box_h, box_w)))

    y0r = max(0, y0 - margin)
    y1r = min(mask_u8.shape[0], y1 + margin + 1)
    x0r = max(0, x0 - margin)
    x1r = min(mask_u8.shape[1], x1 + margin + 1)

    roi_mask = mask_u8[y0r:y1r, x0r:x1r].copy()
    roi_frame = frame[y0r:y1r, x0r:x1r]
    roi_forbidden = None
    if forbidden_mask is not None:
        roi_forbidden = forbidden_mask[y0r:y1r, x0r:x1r].astype(np.uint8)

    roi_u8 = cv2.normalize(roi_frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    roi_blur = cv2.GaussianBlur(roi_u8, (5, 5), 0)

    seed_vals = roi_blur[roi_mask > 0]
    if seed_vals.size < 10:
        return mask_u8

    ring = cv2.dilate(roi_mask, np.ones((7, 7), dtype=np.uint8), iterations=1)
    ring = (ring > 0).astype(np.uint8)
    ring[roi_mask > 0] = 0
    bg_vals = roi_blur[ring > 0]

    seed_low = float(np.percentile(seed_vals, 25))
    if bg_vals.size > 0:
        bg_median = float(np.median(bg_vals))
        intensity_thr = int(np.clip(0.55 * seed_low + 0.45 * bg_median, 0, 255))
    else:
        intensity_thr = int(np.clip(seed_low * 0.9, 0, 255))

    grad_x = cv2.Sobel(roi_blur, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(roi_blur, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(grad_x, grad_y)
    edge_norm = cv2.normalize(edge, None, 0.0, 1.0, cv2.NORM_MINMAX)
    intensity_norm = roi_blur.astype(np.float32) / 255.0

    score = 0.62 * intensity_norm + 0.38 * edge_norm

    original_area = int(np.sum(roi_mask))
    max_drift_px = int(np.clip(2.0 + 0.035 * np.sqrt(max(1, original_area)), 3, 6))
    outside = (1 - roi_mask).astype(np.uint8)
    dist_from_original = cv2.distanceTransform(outside, cv2.DIST_L2, 3)
    allowed_drift = (dist_from_original <= float(max_drift_px)).astype(np.uint8)

    support = cv2.dilate(roi_mask, np.ones((5, 5), dtype=np.uint8), iterations=1)
    support = (support > 0).astype(np.uint8)
    support = (support & allowed_drift).astype(np.uint8)
    if roi_forbidden is not None:
        support[roi_forbidden > 0] = 0

    current = roi_mask.copy().astype(np.uint8)
    k3 = np.ones((3, 3), dtype=np.uint8)

    for _ in range(max(1, int(evolve_iters))):
        dil = cv2.dilate(current, k3, iterations=1)
        ero = cv2.erode(current, k3, iterations=1)
        outer = (dil > 0) & (current == 0) & (support > 0)
        inner = (current > 0) & (ero == 0)

        add_cond = outer & ((roi_blur >= intensity_thr) | (score >= 0.50))
        if roi_forbidden is not None:
            add_cond = add_cond & (roi_forbidden == 0)
        remove_cond = inner & ((roi_blur < intensity_thr - 8) & (score < 0.42))

        current[add_cond] = 1
        current[remove_cond] = 0

        current = cv2.morphologyEx(current, cv2.MORPH_CLOSE, k3)

    contours, _ = cv2.findContours(current, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        contour = max(contours, key=cv2.contourArea)
        pts = contour[:, 0, :].astype(np.float32)
        n_pts = len(pts)
        if n_pts >= 8:
            win = int(max(3, smooth_window))
            if win % 2 == 0:
                win += 1
            win = min(win, n_pts - 1 if n_pts % 2 == 0 else n_pts)
            if win >= 3:
                pad = win // 2
                extended = np.vstack([pts[-pad:], pts, pts[:pad]])
                kernel = np.ones(win, dtype=np.float32) / float(win)
                x_smooth = np.convolve(extended[:, 0], kernel, mode="valid")
                y_smooth = np.convolve(extended[:, 1], kernel, mode="valid")
                smooth_pts = np.stack([x_smooth, y_smooth], axis=1)
                smooth_pts[:, 0] = np.clip(smooth_pts[:, 0], 0, current.shape[1] - 1)
                smooth_pts[:, 1] = np.clip(smooth_pts[:, 1], 0, current.shape[0] - 1)
                poly = np.round(smooth_pts).astype(np.int32).reshape((-1, 1, 2))
                current = np.zeros_like(current, dtype=np.uint8)
                cv2.fillPoly(current, [poly], 1)

    if roi_forbidden is not None:
        current[roi_forbidden > 0] = 0
    current = (current > 0).astype(np.uint8)
    current = current & allowed_drift
    current = cv2.morphologyEx(current, cv2.MORPH_CLOSE, k3)
    current = cv2.morphologyEx(current, cv2.MORPH_OPEN, k3)

    n_labels, labels = cv2.connectedComponents(current)
    if n_labels > 1:
        best_label = 1
        best_overlap = -1
        for label_idx in range(1, n_labels):
            comp = (labels == label_idx).astype(np.uint8)
            overlap = int(np.sum(comp * roi_mask))
            if overlap > best_overlap:
                best_overlap = overlap
                best_label = label_idx
        current = (labels == best_label).astype(np.uint8)

    refined = np.zeros_like(mask_u8)
    refined[y0r:y1r, x0r:x1r] = current

    if not np.any(refined):
        return mask_u8
    return refined.astype(np.uint8)

def click_event(event, x, y, flags, param):
    global mouse_clicks, is_drawing, drawing_points, current_mode
    if current_mode != "edit": return
    
    # Get current display dimensions from globals
    orig_w = globals().get('current_original_width', 1)
    orig_h = globals().get('current_original_image_height', 1)
    disp_w = globals().get('current_display_width', 1)
    disp_h = globals().get('current_display_image_height', 1)
    
    # Check if click is in panel area (below the image)
    if y >= disp_h:
        return
    
    # Remap coordinates from scaled display space to original image space
    x_orig = int(x * orig_w / disp_w)
    y_orig = int(y * orig_h / disp_h)
    
    # Boundary checks
    x_orig = max(0, min(x_orig, orig_w - 1))
    y_orig = max(0, min(y_orig, orig_h - 1))
    
    if event == cv2.EVENT_LBUTTONDOWN:
        is_drawing = True
        drawing_points = [(x_orig, y_orig)]
    elif event == cv2.EVENT_MOUSEMOVE:
        if is_drawing: drawing_points.append((x_orig, y_orig))
    elif event == cv2.EVENT_LBUTTONUP:
        is_drawing = False
        if len(drawing_points) > 10:
            mouse_clicks.append({"type": "polygon", "pts": drawing_points.copy()})
        else:
            mouse_clicks.append({"type": "click", "pt": (x_orig, y_orig)})
        drawing_points = []

def run_correction_gui():
    root = tk.Tk()
    root.withdraw()

    original_tif_folder = filedialog.askdirectory(
        title="Select Original TIF Folder"
    )

    root.destroy()

    if not original_tif_folder:
        return
    global mouse_clicks, current_mode, is_drawing, drawing_points, frame_histories
    global edit_add_mode, two_point_anchor
    global current_original_width, current_original_image_height, current_display_width, current_display_image_height, panel_height
    
    
    while True:
        print("Opens a window for selecting a file for editing")
        data_file_path = select_file_via_gui()

        if not data_file_path:
            print("No file selected. The software is closing.")
            break
        
        base_folder = os.path.dirname(data_file_path)

        # If user selected a file that is already inside corrected_results,
        # overwrite outputs in place. Otherwise (step1 output), write to a
        # corrected_results folder next to the selected file.
        normalized_parts = [
            part.lower()
            for part in os.path.normpath(base_folder).split(os.sep)
            if part
        ]
        in_corrected_results = "corrected_results" in normalized_parts
        if in_corrected_results:
            run_output_folder = base_folder
            print("Selected file is in corrected_results: outputs will be updated in place.")
        else:
            run_output_folder = os.path.join(base_folder, "corrected_results")
            os.makedirs(run_output_folder, exist_ok=True)

        data_file = os.path.basename(data_file_path)
        print("SELECTED FILE:", data_file_path)
       
        tif_filename = data_file.replace("_segmentation_data.npy", "")
        orig_path = os.path.join(original_tif_folder,tif_filename)

        if not os.path.exists(orig_path):
            print(f"Warning: The original tif file was not found in the input folder:\n{orig_path}")
            continue
            
        print(f"\n--- Opens a repair interface for a file: {tif_filename} ---")
        
        # Flush queue structures to prevent cumulative memory leak thread lockups
        mouse_clicks = []
        drawing_points = []
        is_drawing = False
        edit_add_mode = "cellpose"
        two_point_anchor = None
        
        with tiff.TiffFile(orig_path) as tif: 
            images = tif.asarray()
        if len(images.shape) == 2: 
            images = np.expand_dims(images, axis=0)
        frame0 = images[0]
        h, w = frame0.shape[:2]

        panel_height = 290

        aspect_ratio = w / h

        window_height = 700

        window_width = min(int(window_height * aspect_ratio),1400)
               
        cv2.destroyAllWindows()

        cv2.namedWindow("Cell Correction GUI",cv2.WINDOW_NORMAL)
        frame_trackbar_name = "Frame"
        trackbar_state = {"ignore": False}

        def frame_idx_to_trackbar_pos(frame_idx_value):
            return int(frame_idx_value) + 1

        def trackbar_pos_to_frame_idx(trackbar_pos):
            return max(0, int(trackbar_pos) - 1)

        def on_frame_trackbar(pos):
            if not trackbar_state["ignore"]:
                trackbar_state["pending"] = int(pos)

        trackbar_state["pending"] = 1
        cv2.createTrackbar(frame_trackbar_name, "Cell Correction GUI", 1, max(1, len(images)), on_frame_trackbar)
            
        cv2.resizeWindow("Cell Correction GUI",window_width,window_height + panel_height)
        
        # Set window icon
        icon_path = os.path.join(os.path.dirname(__file__), "sister_machine_logo.ico")
        set_window_icon("Cell Correction GUI", icon_path)
        
        try:
            screen_root = tk.Tk()
            screen_root.withdraw()
            screen_w = screen_root.winfo_screenwidth()
            screen_h = screen_root.winfo_screenheight()
            screen_root.destroy()
            x = max(0, int((screen_w - window_width) / 2))
            y = max(0, int((screen_h - (window_height + panel_height)) / 2) - 40)
            cv2.moveWindow("Cell Correction GUI", x, y)
        except Exception:
            cv2.moveWindow("Cell Correction GUI", 50, 20)
            
        cv2.setWindowProperty("Cell Correction GUI",cv2.WND_PROP_TOPMOST,1)
        cv2.waitKey(100)
        cv2.setWindowProperty("Cell Correction GUI",cv2.WND_PROP_TOPMOST,0)
        cv2.setMouseCallback("Cell Correction GUI", click_event)   
        backup_data = np.load( data_file_path,allow_pickle=True).item()
              
        frames_results = [None] * len(images)

        frames_outputs = []
        for frame_idx, frame in enumerate(images):
            chosen_cells = backup_data[frame_idx]["chosen"]
            rendered_img, rendered_result = render_frame_state(frame_idx, frame, chosen_cells)
            frames_outputs.append(rendered_img)
            frames_results[frame_idx] = rendered_result

        

        display_brightness = 1.0
        frame_idx = 0
        skip_to_next_file = False
        
        # Persistent non-volatile baseline layout tracking history arrays
        frame_histories = {i: [copy.deepcopy(backup_data[i]["chosen"])] for i in range(len(images))}
        
        try:
            font_large = ImageFont.truetype("C:/Windows/Fonts/lsans.ttf", size=20)
            font_small = ImageFont.truetype("C:/Windows/Fonts/lsans.ttf", size=15)
        except IOError:
            font_large = ImageFont.load_default()
            font_small = ImageFont.load_default()

        def commit_current_frame_state(frame_idx_local, frame_local, chosen_local):
            rendered_img, rendered_result = render_frame_state(frame_idx_local, frame_local, chosen_local)
            frames_outputs[frame_idx_local] = rendered_img
            frames_results[frame_idx_local] = rendered_result
            backup_data[frame_idx_local]["chosen"] = copy.deepcopy(chosen_local)

        def handle_trackbar_navigation(frame_idx_local, frame_local, chosen_local):
            pending_idx = int(cv2.getTrackbarPos(frame_trackbar_name, "Cell Correction GUI"))
            pending_idx = max(0, min(pending_idx, len(images) - 1))
            if pending_idx == frame_idx_local:
                return frame_idx_local, chosen_local, False

            commit_current_frame_state(frame_idx_local, frame_local, chosen_local)
            current_mode = "view"
            edit_add_mode = "cellpose"
            two_point_anchor = None
            return pending_idx, copy.deepcopy(backup_data[pending_idx]["chosen"]), True

        while frame_idx < len(images) and not skip_to_next_file:
            frame = images[frame_idx]
            
            # Critical fix: Pin the chosen variable map outside the canvas redraw inner loop 
            # to protect manual alterations from getting overwritten by backup data states
            chosen = backup_data[frame_idx]["chosen"]
            all_detected_cells = backup_data[frame_idx]["all"]
            
            current_mode = "view"
            
            while True:
                pending_idx = int(cv2.getTrackbarPos(frame_trackbar_name, "Cell Correction GUI"))
                pending_idx = trackbar_pos_to_frame_idx(min(max(pending_idx, 1), len(images)))
                if pending_idx != frame_idx:
                    commit_current_frame_state(frame_idx, frame, chosen)
                    frame_idx = pending_idx
                    chosen = copy.deepcopy(backup_data[frame_idx]["chosen"])
                    all_detected_cells = backup_data[frame_idx]["all"]
                    current_mode = "view"
                    edit_add_mode = "cellpose"
                    two_point_anchor = None
                    cv2.setTrackbarPos(frame_trackbar_name, "Cell Correction GUI", frame_idx_to_trackbar_pos(frame_idx))
                    break

                # 1. יצירת התמונה הבסיסית
                base_img = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                if display_brightness != 1.0:
                    base_img = cv2.convertScaleAbs(base_img, alpha=display_brightness, beta=0)
                display_img = cv2.cvtColor(base_img, cv2.COLOR_GRAY2BGR)

                # 2. ציור קווי המתאר (על התמונה המקורית)
                for i, cell in enumerate(chosen):
                    side = "Left" if i == 0 else "Right"
                    color = ((0, 255, 0) if side == "Left" else (0, 0, 255))
                    draw_cell_outline(display_img, cell["mask"], color)

                # 3. כאן מתבצע ה-Resize לתמונה בלבד!
                # נשתמש ב-1400/800 כדוגמה, תשתמש בערכים שלך
                h, w_img = display_img.shape[:2]
                scale = min(1400 / w_img, 700 / h)
                display_resized = cv2.resize(display_img, (int(w_img * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)

                # 4. יצירת פאנל שחור נקי בגודל הקבוע (200 פיקסלים) וברוחב המותאם לתמונה המוגדלת
                panel = np.zeros((panel_height, display_resized.shape[1], 3), dtype=np.uint8)
                
                # 5. כתיבת הטקסט על הפאנל (בלי resize)
                pil_img = Image.fromarray(cv2.cvtColor(panel, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(pil_img) 
                
                
                draw.text((10, 14), f"Frame {frame_idx+1}/{len(images)}", fill=(255, 255, 255), font=font_large)
                draw.text((10, 50), "[D]/[Space]: Next Frame", fill=(0, 255, 255), font=font_large)
                draw.text((10, 90), "[A]: Previous Frame", fill=(0, 255, 255), font=font_large)
                draw.text((10, 129), "[E]: Enter edit mode", fill=(0, 255, 255), font=font_large)
                draw.text((10, 172), "[ESC]: Save & Exit", fill=(0, 255, 255), font=font_large)
                draw.text((10, 212), "Note: Keyboard should be in English", fill=(255, 255, 0), font=font_small)
                # 6. חיבור סופי: התמונה המוגדלת למעלה, והפאנל החלק למטה
                final_display = np.vstack([display_resized, cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)])
                
                # 7. הצגה
                cv2.imshow("Cell Correction GUI", final_display)
                
                key = cv2.waitKey(30)

                key_clean = key & 0xFF if key != -1 else -1
                
                # Asynchronous thread safe Undo logic targeting isolated frame checkpoints
                if key_clean in [26, ord("z"), ord("Z")]:
                    if len(frame_histories[frame_idx]) > 1:
                        frame_histories[frame_idx].pop()
                        chosen = copy.deepcopy(frame_histories[frame_idx][-1])
                        backup_data[frame_idx]["chosen"] = chosen
                        print("[Undo]The last action in this frame was successfully undone!")
                    else:
                        print("[Undo] There are no further actions to undo in the current frame.")
                    continue
                    
                elif key_clean in [ord("n"), ord("N")]:
                    skip_to_next_file = True
                    break
                elif key_clean in [ord("d"), ord("D"), 32]:
                    commit_current_frame_state(frame_idx, frame, chosen)
                    
                    frame_idx += 1
                    cv2.setTrackbarPos(frame_trackbar_name, "Cell Correction GUI", frame_idx_to_trackbar_pos(frame_idx))
                    break
                    
                elif key_clean in [ord("a"), ord("A")]:
                    commit_current_frame_state(frame_idx, frame, chosen)
                    if frame_idx > 0:
                        frame_idx -= 1
                    cv2.setTrackbarPos(frame_trackbar_name, "Cell Correction GUI", frame_idx_to_trackbar_pos(frame_idx))
                    break
                    
                elif key_clean in [ord("+"), ord("=")]:
                    display_brightness = min(display_brightness + 0.2, 3.0)
                elif key_clean == ord("-"):
                    display_brightness = max(display_brightness - 0.2, 0.4)
                    
                
                    
                elif key_clean == 27:
                    commit_current_frame_state(frame_idx, frame, chosen)
                    skip_to_next_file = True
                    break
                    
                elif key_clean in [ord("e"), ord("E")]:
                    print("--- Edit mode active ---")
                    current_mode = "edit"
                    edit_tool = "draw"
                    edit_add_mode = "cellpose"
                    two_point_anchor = None
                    
                    # אתחול מחסנית היסטוריה (Undo)
                    history_stack = []

                    while True:
                        # תצוגה והוראות
                        base_img = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                        display_img = cv2.cvtColor(base_img, cv2.COLOR_GRAY2BGR)
                        
                        # 1. ציור קווי מתאר של התאים שנבחרו
                        for cell in chosen: 
                            if "mask" in cell:
                                draw_cell_outline(display_img, cell["mask"], (255, 255, 0))

                        if edit_add_mode == "two_point" and two_point_anchor is not None:
                            cv2.circle(
                                display_img,
                                two_point_anchor,
                                int(CONFIG["two_point_anchor_radius"]),
                                (255, 255, 0),
                                -1,
                            )
                            cv2.putText(
                                display_img,
                                "Top point selected - click bottom point",
                                (max(10, two_point_anchor[0] - 120), max(20, two_point_anchor[1] - 12)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (255, 255, 0),
                                1,
                                cv2.LINE_AA,
                            )
                        
                        # 2. הצגת קו ציור דק בזמן אמת
                        live_pts = globals().get('drawing_points', [])
                        if len(live_pts) > 1:
                            pts_line = np.array(live_pts, dtype=np.int32).reshape((-1, 1, 2))
                            cv2.polylines(display_img, [pts_line], isClosed=False, color=(0, 255, 0), thickness=1)
                        
                        # 3. סרגל כלים תחתון - עם scaling כמו view mode
                        h_orig, w_orig = display_img.shape[:2]
                        scale = min(1400 / w_orig, 700 / h_orig)
                        display_resized = cv2.resize(display_img, (int(w_orig * scale), int(h_orig * scale)), interpolation=cv2.INTER_LINEAR)
                        
                        # עדכון globals לתיקון קואורדינטות עכבר
                        globals()['current_original_width'] = w_orig
                        globals()['current_original_image_height'] = h_orig
                        globals()['current_display_width'] = display_resized.shape[1]
                        globals()['current_display_image_height'] = display_resized.shape[0]
                        
                        display_with_panel = np.vstack([display_resized, np.zeros((panel_height, display_resized.shape[1], 3), dtype=np.uint8)])
                        pil_status_img = Image.fromarray(cv2.cvtColor(display_with_panel, cv2.COLOR_BGR2RGB))
                        draw_status = ImageDraw.Draw(pil_status_img) 

                        
                        status_text_1 = "[D] Delete and Draw"
                        status_text_2 = " 1. Click on the cell to delete"
                        status_text_3 = " 2. Then click new cell / draw polygon"
                        status_text_4 = "Or [T] Toggle 2-point to add new cell\n    (top click then bottom click)"
                        status_text_5 = "[S] Smooth selected cell mask (contour-based)"
                        status_text_6 = "[Z] Undo last action"
                        status_text_7 = "[ESC] Finish"

                        # כתיבת הטקסטים (שים לב: צבע BGR של OpenCV (0, 255, 255) תורגם ל-RGB של Pillow (255, 255, 0) כדי להישאר צהוב)
                        h_scaled = int(h_orig * scale)
                        draw_status.text((10, h_scaled + 13), status_text_1, fill=(255, 255, 0), font=font_large)
                        draw_status.text((10, h_scaled + 43), status_text_2, fill=(0, 255, 255), font=font_small)
                        draw_status.text((10, h_scaled + 73), status_text_3, fill=(0, 255, 255), font=font_small)
                        draw_status.text((10, h_scaled + 110), status_text_4, fill=(0, 255, 255), font=font_small)
                        draw_status.text((10, h_scaled + 152), status_text_5, fill=(255, 255, 0), font=font_small)
                        draw_status.text((10, h_scaled + 186), status_text_6, fill=(255, 255, 0), font=font_large)
                        draw_status.text((10, h_scaled + 226), status_text_7, fill=(255, 255, 0), font=font_large)
                        display_img = cv2.cvtColor(np.array(pil_status_img), cv2.COLOR_RGB2BGR)
                        cv2.imshow("Cell Correction GUI", display_img)
                        
                        key = cv2.waitKey(30) & 0xFF
                        
                        if key == 27: 
                            break
                            
                        if key == ord('d') or key == ord('D'): 
                            edit_tool = "delete"
                            two_point_anchor = None
                            print("--- Eraser tool activated ---")

                        if key == ord('s') or key == ord('S'):
                            edit_tool = "smooth"
                            two_point_anchor = None
                            print("--- Smooth tool activated: click a cell to smooth its mask contour ---")

                        if key in [ord('t'), ord('T')]:
                            if edit_add_mode == "cellpose":
                                edit_add_mode = "two_point"
                                two_point_anchor = None
                                print("--- Two-point add mode ON (top click, then bottom click) ---")
                            else:
                                edit_add_mode = "cellpose"
                                two_point_anchor = None
                                print("--- Two-point add mode OFF (Cellpose click add active) ---")
                            
                        if key in [26, ord('z'), ord('Z')]:  
                            if history_stack:
                                chosen = history_stack.pop()
                                backup_data[frame_idx]["chosen"] = copy.deepcopy(chosen)
                                print("--- Last action undone(Undo) ---")
                        
                        # טיפול בלחיצות עכבר מהתור
                        if mouse_clicks:
                            click = mouse_clicks.pop(0)
                            click_type = click.get("type", "click")
                            
                            # --- 1. טיפול בציור תא חדש עם החלקת קואורדינטות (Moving Average) ---
                            if click_type == "polygon":
                                points = click.get("pts", [])
                                if len(points) > 5:  # צריך מספיק נקודות כדי להחליק
                                    history_stack.append(copy.deepcopy(chosen))
                                    frame_histories[frame_idx].append(copy.deepcopy(chosen))
                                    
                                    # אלגוריתם החלקה: ממוצע נע על קואורדינטות ה-X וה-Y של העכבר
                                    smoothed_points = []
                                    window_size = 11  # ככל שהחלון גדול יותר, ההחלקה תהיה חזקה ועגולה יותר
                                    
                                    for i in range(len(points)):
                                        # איסוף שכנים מסביב לנקודה הנוכחית
                                        start_idx = max(0, i - window_size // 2)
                                        end_idx = min(len(points), i + window_size // 2 + 1)
                                        neighbors = points[start_idx:end_idx]
                                        
                                        # חישוב ממוצע המיקום של השכנים
                                        avg_x = int(sum(p[0] for p in neighbors) / len(neighbors))
                                        avg_y = int(sum(p[1] for p in neighbors) / len(neighbors))
                                        smoothed_points.append((avg_x, avg_y))
                                    
                                    # יצירת מסכה בינארית מהנקודות המוחלקות החדשות
                                    custom_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                                    pts_array = np.array(smoothed_points, dtype=np.int32)
                                    cv2.fillPoly(custom_mask, [pts_array], 1)
                                    
                                    # חישוב מרכז המסה
                                    M = cv2.moments(custom_mask)
                                    if M["m00"] != 0:
                                        cx = int(M["m10"] / M["m00"])
                                        cy = int(M["m01"] / M["m00"])
                                    else:
                                        cx, cy = smoothed_points[0]
                                    
                                    custom_cell = {
                                        "mask": custom_mask,
                                        "cx": cx,
                                        "cy": cy,
                                        "area": int(np.sum(custom_mask)),
                                        "intensity": float(np.mean(frame[custom_mask > 0])) if np.any(custom_mask) else 0.0,
                                        "type": "custom"
                                    }
                                    
                                    chosen.append(custom_cell)
                                    print("Cell was added successfully.")
                                
                                chosen = sorted(chosen, key=lambda x: x["cx"])
                                backup_data[frame_idx]["chosen"] = chosen

                            # --- 2. טיפול בקליק בודד (מחיקה או הוספת Cellpose) ---
                            elif click_type == "click":
                                pt = click.get("pt", None)
                                if pt is not None and isinstance(pt, (tuple, list)) and len(pt) == 2:
                                    click_x, click_y = pt[0], pt[1]
                                    
                                    if edit_tool == "delete":
                                        history_stack.append(copy.deepcopy(chosen))
                                        frame_histories[frame_idx].append(copy.deepcopy(chosen))
                                        idx_del_best, min_dist = None, float("inf")
                                        
                                        for idx, cell in enumerate(chosen):
                                            dist = np.sqrt((cell["cx"] - click_x)**2 + (cell["cy"] - click_y)**2)
                                            if dist < min_dist:
                                                min_dist = dist
                                                idx_del_best = idx
                                        
                                        if idx_del_best is not None and min_dist < 60:  
                                            del chosen[idx_del_best]
                                            print("Cell was deleted successfully")
                                        
                                        edit_tool = "draw"

                                    elif edit_tool == "smooth":
                                        idx_target, min_dist = None, float("inf")
                                        for idx, cell in enumerate(chosen):
                                            dist = np.sqrt((cell["cx"] - click_x) ** 2 + (cell["cy"] - click_y) ** 2)
                                            if dist < min_dist:
                                                min_dist = dist
                                                idx_target = idx

                                        if idx_target is not None and min_dist < 70:
                                            target_cell = chosen[idx_target]
                                            forbidden_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
                                            target_mask_u8 = target_cell["mask"].astype(np.uint8)

                                            def should_skip_as_target(candidate_cell):
                                                cand_mask = candidate_cell.get("mask")
                                                if cand_mask is None:
                                                    return False
                                                cand_mask_u8 = cand_mask.astype(np.uint8)
                                                inter = int(np.sum((cand_mask_u8 > 0) & (target_mask_u8 > 0)))
                                                if inter == 0:
                                                    return False
                                                union = int(np.sum((cand_mask_u8 > 0) | (target_mask_u8 > 0)))
                                                iou = (inter / union) if union > 0 else 0.0
                                                return iou > 0.35

                                            for other_idx, other_cell in enumerate(chosen):
                                                if other_idx == idx_target:
                                                    continue
                                                other_mask = other_cell.get("mask")
                                                if other_mask is None:
                                                    continue
                                                forbidden_mask = np.maximum(forbidden_mask, other_mask.astype(np.uint8))

                                            detected_cells = locals().get('all_detected_cells', globals().get('all_detected_cells', []))
                                            for detected_cell in detected_cells:
                                                if should_skip_as_target(detected_cell):
                                                    continue
                                                det_mask = detected_cell.get("mask")
                                                if det_mask is None:
                                                    continue
                                                forbidden_mask = np.maximum(forbidden_mask, det_mask.astype(np.uint8))

                                            # A slight safety margin prevents boundary drift into adjacent detections.
                                            forbidden_mask = cv2.dilate(
                                                forbidden_mask,
                                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                                                iterations=1,
                                            )
                                            forbidden_mask[target_mask_u8 > 0] = 0

                                            smoothed_mask = smooth_mask_by_contour(
                                                target_cell["mask"],
                                                frame,
                                                forbidden_mask=forbidden_mask,
                                            )

                                            if np.any(smoothed_mask):
                                                history_stack.append(copy.deepcopy(chosen))
                                                frame_histories[frame_idx].append(copy.deepcopy(chosen))
                                                target_cell["mask"] = smoothed_mask

                                                M = cv2.moments(smoothed_mask)
                                                if M["m00"] != 0:
                                                    target_cell["cx"] = int(M["m10"] / M["m00"])
                                                    target_cell["cy"] = int(M["m01"] / M["m00"])

                                                ensure_cell_metrics(target_cell, frame)
                                                chosen[idx_target] = target_cell
                                                print("Cell mask was smoothed successfully")
                                            else:
                                                print("Smoothing failed: resulting mask is empty")
                                        else:
                                            print("No nearby cell found to smooth")

                                        edit_tool = "draw"
                                        
                                    elif edit_tool == "draw":
                                        detected_cells = locals().get('all_detected_cells', globals().get('all_detected_cells', []))

                                        if edit_add_mode == "two_point":
                                            if two_point_anchor is None:
                                                two_point_anchor = (click_x, click_y)
                                                print("Top point captured. Now click bottom point.")
                                            else:
                                                reference_cells = list(chosen) + list(detected_cells)
                                                auto_cell = create_cell_from_two_points(
                                                    frame,
                                                    two_point_anchor,
                                                    (click_x, click_y),
                                                    reference_cells,
                                                )
                                                two_point_anchor = None

                                                if auto_cell is not None:
                                                    history_stack.append(copy.deepcopy(chosen))
                                                    frame_histories[frame_idx].append(copy.deepcopy(chosen))
                                                    auto_cell = ensure_cell_metrics(auto_cell, frame)
                                                    chosen.append(auto_cell)
                                                    print("Cell was added successfully (2-point auto mode)")
                                                else:
                                                    print("Two-point add failed: points are too close or invalid.")
                                        else:
                                            history_stack.append(copy.deepcopy(chosen))
                                            frame_histories[frame_idx].append(copy.deepcopy(chosen))
                                            best_add_cell, min_dist = None, float("inf")

                                            for cell in detected_cells:
                                                dist = np.sqrt((cell["cx"] - click_x)**2 + (cell["cy"] - click_y)**2)
                                                if dist < min_dist:
                                                    min_dist = dist
                                                    best_add_cell = cell

                                            if best_add_cell is not None and min_dist < 60:
                                                if not any(c['cx'] == best_add_cell['cx'] and c['cy'] == best_add_cell['cy'] for c in chosen):
                                                    chosen.append(best_add_cell)
                                                    print("Cell was added successfully")
                                    
                                    chosen = sorted(chosen, key=lambda x: x["cx"])
                                    backup_data[frame_idx]["chosen"] = chosen

                        pending_idx = int(cv2.getTrackbarPos(frame_trackbar_name, "Cell Correction GUI"))
                        pending_idx = trackbar_pos_to_frame_idx(min(max(pending_idx, 1), len(images)))
                        if pending_idx != frame_idx:
                            commit_current_frame_state(frame_idx, frame, chosen)
                            frame_idx = pending_idx
                            chosen = copy.deepcopy(backup_data[frame_idx]["chosen"])
                            all_detected_cells = backup_data[frame_idx]["all"]
                            cv2.setTrackbarPos(frame_trackbar_name, "Cell Correction GUI", frame_idx_to_trackbar_pos(frame_idx))
                            break


            if skip_to_next_file:
                cv2.destroyWindow("Cell Correction GUI")
                
                
        base_name = tif_filename.replace(".tif", "").replace(".TIF", "")
        np.save(os.path.join(run_output_folder, data_file), backup_data)
        
        valid_outputs = [img if img is not None else np.zeros((h, w, 3), dtype=np.uint8) for img in frames_outputs]
        tiff.imwrite(os.path.join(run_output_folder, f"{base_name}_corrected_analyzed.tif"), np.array(valid_outputs), photometric="rgb")
        
        with open(os.path.join(run_output_folder, f"{base_name}_FINAL_corrected_data.csv"), "w", newline="") as f:
            w_csv = csv.writer(f)
            w_csv.writerow(["Frame", "Side", "Length_Microns", "Perimeter_Microns", "Circularity", "Area_Pixels", "Mean_Intensity", "Center_X", "Center_Y"])
            for d in frames_results:
                if d is not None:
                    for s in ["Left", "Right"]:
                        cell_data = d[s]
                        if cell_data is not None:
                            w_csv.writerow([d["Frame"], s, cell_data["Length_Microns"], cell_data["Perimeter_Microns"], cell_data["Circularity"], cell_data["Area_Pixels"], cell_data["Mean_Intensity"], cell_data["Center_X"], cell_data["Center_Y"]])
                        else:
                            w_csv.writerow([d["Frame"], s, 0, 0, 0, 0, 0, 0, 0])
        if skip_to_next_file:
            continue
                            
        print(f"The files were successfully updated and saved in: {base_name} ")

if __name__ == "__main__":
    print(
        "Running Manual Correction...",
    )