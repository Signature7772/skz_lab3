#!/usr/bin/env python3
"""
lab4_segment_and_compose.py
Лабораторна 4: сегментація об'єктів на відеозображеннях і перенос на новий фон (Python, OpenCV)

Запуск:
    python lab4_segment_and_compose.py --obj object_video.mp4 --bg background.mp4
Або без аргументів — використовуються стандартні імена у поточній папці.
"""

import cv2
import numpy as np
import os
import argparse
from math import pi, sin

# ------------------------ ПАРАМЕТРИ (підганяй під власні кадри) ------------------------
DEFAULT_OBJ = "object_video.mp4"
DEFAULT_BG  = "background.mp4"

params = {
    "out_dir": "out_frames",
    "debug_dir": "out_frames/debug",
    "frames_dir_obj": "frames_obj",
    "frames_dir_bg": "frames_bg",
    "resize_hw": (480, 640),   # (height, width)
    "num_frames": 100,
    "fps": None,               # None -> бери fps з відео (object) або 10
    # колірні/маскові пороги
    "edge_width": 40,
    "adaptive_color_scale": 2.5,
    "adaptive_color_min": 30,
    "gray_range_min": np.array([120,120,115], dtype=np.float32),
    "gray_range_max": np.array([220,220,220], dtype=np.float32),
    "exclude_tolerance": 35,
    "exclude_specific_colors": np.array([
        [139,140,131],
        [146,147,138],
        [161,164,157],
        [181,179,180],
        [185,180,184],
        [192,194,194],
        [170,170,165],
        [150,150,145],
        [207,207,207],
    ], dtype=np.float32),
    "specific_tolerance": 30,
    # морфологія
    "se_close_radius": 15,
    "se_dilate_radius": 2,
    "min_area": 1500,
    # згладжування країв (alpha)
    "edge_blur_width": 55,   # ширина переходу в пікселях
    "gaussian_sigma": 10,
    "final_blur_sigma": 8,
    "pre_erode_radius": 8,
    # інше
    "select_roi": True,      # якщо True — використовуємо прямокутник в центрі як ROI
    "verbose": True
}
# -----------------------------------------------------------------------------

# ------------------------ ДОПОМОЖНІ ФУНКЦІЇ ------------------------

def ensure_dirs():
    for d in (params["out_dir"], params["debug_dir"], params["frames_dir_obj"], params["frames_dir_bg"]):
        if not os.path.exists(d):
            os.makedirs(d)

def extract_frames(video_path, out_dir, prefix, max_frames):
    """Розбиває відео на кадри BMP. Повертає (n_frames, fps_used)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Не вдалося відкрити відео: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or None
    h_target, w_target = params["resize_hw"]
    i = 0
    while i < max_frames and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (w_target, h_target))
        fn = os.path.join(out_dir, f"{prefix}_{i+1:03d}.bmp")
        cv2.imwrite(fn, frame)
        i += 1
    cap.release()
    return i, fps

def student_grad_4x4(img):
    """
    Градієнтний метод як у студента (вікно 4x4 сумує горизонтальні/вертикальні абсолютні різниці
    для кожного RGB-каналу), повертає float матрицю градієнта.
    Реалізовано векторно: для всіх (ii,jj) з -1..2 рахуємо одночасно.
    """
    I = img.astype(np.float32)
    h,w,_ = I.shape
    # pad (reflect) to safely compute offsets
    pad = 2
    Ipad = np.pad(I, ((pad,pad),(pad,pad),(0,0)), mode='reflect')
    grad = np.zeros((h,w), dtype=np.float32)
    for ii in (-1,0,1,2):
        for jj in (-1,0,1,2):
            a = Ipad[pad+ii:pad+ii+h, pad+jj:pad+jj+w, :]
            up = Ipad[pad+ii-1:pad+ii-1+h, pad+jj:pad+jj+w, :]
            left = Ipad[pad+ii:pad+ii+h, pad+jj-1:pad+jj-1+w, :]
            grad += np.abs(a - up).mean(axis=2)
            grad += np.abs(a - left).mean(axis=2)
    grad = grad / 4.0  # як у студенті
    return grad

def build_bg_samples(img, edge_width):
    """Збирає пікселі з країв кадру для оцінки кольору фону."""
    h,w,_ = img.shape
    ew = min(edge_width, h//4, w//4)
    top = img[0:ew,:,:].reshape(-1,3)
    bottom = img[h-ew:h,:,:].reshape(-1,3)
    left = img[:,0:ew,:].reshape(-1,3)
    right = img[:,w-ew:w,:].reshape(-1,3)
    samples = np.vstack((top,bottom,left,right)).astype(np.float32)
    return samples

def make_disk_kernel(radius):
    if radius <= 0:
        return np.ones((1,1), dtype=np.uint8)
    r = radius
    Y,X = np.ogrid[-r:r+1, -r:r+1]
    mask = (X*X + Y*Y) <= (r+0.0)**2
    return mask.astype(np.uint8)

def fill_holes_opencv(bin_img):
    """Заповнення дірок у бінарному зображенні за допомогою floodFill на інвертованому масці."""
    bin_u = (bin_img > 0).astype(np.uint8) * 255
    h,w = bin_u.shape
    mask = np.zeros((h+2, w+2), np.uint8)
    # floodFill background from (0,0) on inverted
    inv = cv2.bitwise_not(bin_u)
    im_f = inv.copy()
    cv2.floodFill(im_f, mask, (0,0), 255)
    # im_f now filled background; invert and OR with original to fill holes
    filled = cv2.bitwise_or(bin_u, cv2.bitwise_not(im_f))
    return (filled > 0).astype(np.uint8)

def remove_small_components(bin_img, min_area):
    """Повертає маску, де видалено компоненти менші за min_area."""
    nb, labels, stats, _ = cv2.connectedComponentsWithStats(bin_img.astype(np.uint8), connectivity=8)
    out = np.zeros_like(bin_img, dtype=np.uint8)
    for i in range(1, nb):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            out[labels==i] = 1
    return out

def choose_largest_component(bin_img):
    nb, labels, stats, _ = cv2.connectedComponentsWithStats(bin_img.astype(np.uint8), connectivity=8)
    if nb <= 1:
        return bin_img
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = 1 + int(np.argmax(areas))
    return (labels == idx).astype(np.uint8)

def s_shaped(x):
    """S-подібна функція на вході x в [0..1] -> [0..1]"""
    return 0.5 * (1 + np.sin((x - 0.5) * pi))

# ------------------------ ГОЛОВНИЙ РОБОЧИЙ ПРОЦЕС ------------------------

def process_video(obj_video, bg_video):
    ensure_dirs()

    # 1) Розбиваємо відео на кадри (якщо потрібно)
    # Якщо у frames_dir вже є кадри — пропускаємо розбиття.
    obj_dir = params["frames_dir_obj"]
    bg_dir  = params["frames_dir_bg"]
    maxf = params["num_frames"]

    # object frames
    existing = sorted([f for f in os.listdir(obj_dir) if f.lower().endswith('.bmp')])
    if len(existing) == 0 and obj_video:
        if params["verbose"]: print("Розбиваю object video на кадри ...")
        n_obj, fps = extract_frames_wrapper(obj_video, obj_dir, "object_frame", maxf)
        if params["verbose"]: print(f"Збережено {n_obj} кадрів object, fps={fps}")
    else:
        fps = None
    # background frames
    existing_bg = sorted([f for f in os.listdir(bg_dir) if f.lower().endswith('.bmp')])
    if len(existing_bg) == 0 and bg_video:
        if params["verbose"]: print("Розбиваю background video на кадри ...")
        n_bg, fps_bg = extract_frames_wrapper(bg_video, bg_dir, maxf=maxf, prefix="bg_frame")
        if params["verbose"]: print(f"Збережено {n_bg} кадрів background")
    # set fps
    if params["fps"] is None:
        if fps is None:
            params["fps"] = 10
        else:
            params["fps"] = int(round(fps))

    # list frames
    obj_files = sorted([f for f in os.listdir(obj_dir) if f.lower().endswith('.bmp')])
    bg_files  = sorted([f for f in os.listdir(bg_dir) if f.lower().endswith('.bmp')])

    N = min(len(obj_files), params["num_frames"])
    if N == 0:
        raise RuntimeError("Немає кадрів для обробки.")
    if params["verbose"]:
        print(f"Починаю обробку {N} кадрів (фон має {len(bg_files)} кадрів).")

    # Processing loop
    first_grad_max = 1.0
    for i in range(N):
        obj_path = os.path.join(obj_dir, obj_files[i])
        bg_path  = os.path.join(bg_dir,  bg_files[min(i, len(bg_files)-1)])
        frame_obj = cv2.imread(obj_path)
        frame_bg  = cv2.imread(bg_path)
        H,W = params["resize_hw"]

        # 1) gradient map (student 4x4)
        grad = student_grad_4x4(frame_obj)
        if i == 0:
            first_grad_max = grad.max() if grad.max() > 0 else 1.0
        # 2) sample background from borders
        samples = build_bg_samples(frame_obj, params["edge_width"])
        bg_color = np.median(samples, axis=0)    # median color
        bg_std = np.std(samples, axis=0)

        # 3) color distance mask (object pixels differ from border median)
        color_dist = np.sqrt(((frame_obj[:,:,0].astype(np.float32) - bg_color[0])**2) +
                             ((frame_obj[:,:,1].astype(np.float32) - bg_color[1])**2) +
                             ((frame_obj[:,:,2].astype(np.float32) - bg_color[2])**2))
        adaptive_thr = max(params["adaptive_color_scale"] * bg_std.mean(), params["adaptive_color_min"])
        mask_color = (color_dist > adaptive_thr)

        # 4) gradient mask (threshold at 70-th percentile of grad)
        thr = np.percentile(grad.ravel(), 70)
        mask_grad = (grad > thr)

        # 5) exclude gray-range & specific colors & low saturation
        R = frame_obj[:,:,2].astype(np.float32)  # note: OpenCV BGR
        Gc = frame_obj[:,:,1].astype(np.float32)
        B = frame_obj[:,:,0].astype(np.float32)
        in_gray = ((R >= params["gray_range_min"][0]) & (R <= params["gray_range_max"][0]) &
                   (Gc >= params["gray_range_min"][1]) & (Gc <= params["gray_range_max"][1]) &
                   (B >= params["gray_range_min"][2]) & (B <= params["gray_range_max"][2]))
        gray_center = (params["gray_range_min"] + params["gray_range_max"]) / 2.0
        gray_dist = np.sqrt((R - gray_center[0])**2 + (Gc - gray_center[1])**2 + (B - gray_center[2])**2)
        near_gray = (gray_dist < params["exclude_tolerance"])

        near_specific = np.zeros((H,W), dtype=bool)
        for targ in params["exclude_specific_colors"]:
            d = np.sqrt((R - targ[2])**2 + (Gc - targ[1])**2 + (B - targ[0])**2)
            near_specific |= (d < params["specific_tolerance"])

        hsv = cv2.cvtColor(frame_obj, cv2.COLOR_BGR2HSV).astype(np.float32)
        S = hsv[:,:,1] / 255.0
        V = hsv[:,:,2] / 255.0
        low_sat = (S < 0.25) & (V > 0.35) & (V < 0.85)

        mask_exclude = ~(in_gray | near_gray | near_specific | low_sat)

        # 6) ROI rectangle (central rectangle similar to student)
        if params["select_roi"]:
            x = int(W * 0.22); y = int(H * 0.12); w_rect = int(W * 0.62); h_rect = int(H * 0.77)
            roi = np.zeros((H,W), dtype=bool)
            roi[y:y+h_rect, x:x+w_rect] = True
        else:
            roi = np.ones((H,W), dtype=bool)

        # 7) combined mask
        mask_object = (mask_color | mask_grad) & roi & mask_exclude

        # 8) morphological cleaning: closing, fill holes, remove small
        se_close = make_disk_kernel(params["se_close_radius"])
        mask_close = cv2.morphologyEx(mask_object.astype(np.uint8), cv2.MORPH_CLOSE, se_close)
        mask_filled = fill_holes_opencv(mask_close)
        mask_clean = remove_small_components(mask_filled, params["min_area"])
        if mask_clean.sum() == 0:
            # fallback: choose largest component of mask_filled even if small
            mask_clean = choose_largest_component(mask_filled)

        # dilate and final fill
        se_dil = make_disk_kernel(params["se_dilate_radius"])
        mask_final = cv2.dilate(mask_clean.astype(np.uint8), se_dil, iterations=1)
        mask_final = fill_holes_opencv(mask_final)

        # 9) Smooth/alpha creation: core erosion + distance transform -> S-shaped mapping
        se_er = make_disk_kernel(params["pre_erode_radius"])
        mask_core = cv2.erode(mask_final.astype(np.uint8), se_er, iterations=1)
        # distance from every pixel to nearest core pixel (0 inside core -> dt=0)
        inv_core = (mask_core == 0).astype(np.uint8)
        # cv2.distanceTransform expects non-zero pixels to compute distance to zero? Use mask_core==0
        dt = cv2.distanceTransform(inv_core, distanceType=cv2.DIST_L2, maskSize=5)
        # normalized distance (0..1) where 0 at core edge, increases outside
        norm = 1.0 - np.clip(dt / (params["edge_blur_width"] + 1e-9), 0.0, 1.0)
        alpha = s_shaped(norm)  # S-shaped softstep
        # ensure inside mask_core remains 1
        alpha[mask_core.astype(bool)] = 1.0
        # optionally blur alpha further
        ksize = int(round(params["gaussian_sigma"])) * 2 + 1
        alpha = cv2.GaussianBlur(alpha.astype(np.float32), (ksize, ksize), params["gaussian_sigma"])
        alpha = np.clip(alpha, 0.0, 1.0)

        # 10) Composite
        comp = np.empty_like(frame_obj, dtype=np.uint8)
        for c in range(3):
            comp[:,:,c] = (alpha * frame_obj[:,:,c].astype(np.float32) + (1.0 - alpha) * frame_bg[:,:,c].astype(np.float32)).astype(np.uint8)

        # 11) Save results
        out_name = os.path.join(params["out_dir"], f"new_frame_{i+1:03d}.bmp")
        cv2.imwrite(out_name, comp)

        # debug save for first frame
        if i == 0:
            cv2.imwrite(os.path.join(params["debug_dir"], "original_object.png"), frame_obj)
            cv2.imwrite(os.path.join(params["debug_dir"], "original_background.png"), frame_bg)
            gvis = (255.0 * (grad / first_grad_max)).clip(0,255).astype(np.uint8)
            cv2.imwrite(os.path.join(params["debug_dir"], "gradient.png"), gvis)
            cv2.imwrite(os.path.join(params["debug_dir"], "mask_initial.png"), (255*mask_object.astype(np.uint8)))
            cv2.imwrite(os.path.join(params["debug_dir"], "mask_final.png"), (255*mask_final.astype(np.uint8)))
            cv2.imwrite(os.path.join(params["debug_dir"], "mask_smooth.png"), (255*alpha).astype(np.uint8))
            cv2.imwrite(os.path.join(params["debug_dir"], "result.png"), comp)
            print("Діагностичні файли збережено у:", params["debug_dir"])
            print(f"Площа об'єкта: {mask_final.sum()} пікселів ({100.0*mask_final.sum()/(H*W):.2f}%)")

    # 12) build AVI from saved frames
    build_avi_from_frames(params["out_dir"], "new_frame_%03d.bmp", params["outVideoName"], fps=params["fps"], num_frames=N)
    print("Готово. Результат записано в", params["outVideoName"])


# ----------------- Додаткові утиліти для відео -----------------

def extract_frames_wrapper(video_path, out_dir, prefix, maxf):
    """wrapper: повертає (n_frames, fps)"""
    n, fps = extract_frames(video_path, out_dir, prefix, maxf)
    return n, fps

def build_avi_from_frames(frames_dir, pattern, out_name, fps=10, num_frames=None):
    # pattern like 'new_frame_%03d.bmp' — зчитує у порядку natural sort
    files = sorted([f for f in os.listdir(frames_dir) if f.lower().endswith('.bmp') and f.startswith(pattern.split('%')[0])])
    if num_frames:
        files = files[:num_frames]
    if len(files) == 0:
        raise RuntimeError("Немає кадрів для складання відео.")
    # read first to get size
    first = cv2.imread(os.path.join(frames_dir, files[0]))
    h,w,_ = first.shape
    # Try 'XVID' codec — універсальний; якщо не працює, спробуй 'MJPG'
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    out = cv2.VideoWriter(out_name, fourcc, fps, (w,h))
    for fn in files:
        f = cv2.imread(os.path.join(frames_dir, fn))
        out.write(f)
    out.release()

# ----------------- CLI -----------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--obj", help="object video (mp4)", default=DEFAULT_OBJ)
    ap.add_argument("--bg", help="background video (mp4)", default=DEFAULT_BG)
    ap.add_argument("--frames", help="max frames to process", type=int, default=params["num_frames"])
    ap.add_argument("--out", help="output avi name", default="result_output.avi")
    args = ap.parse_args()
    params["num_frames"] = args.frames
    params["outVideoName"] = args.out
    obj = args.obj if args.obj and os.path.exists(args.obj) else None
    bg  = args.bg  if args.bg  and os.path.exists(args.bg)  else None
    if obj is None and not os.listdir(params["frames_dir_obj"]):
        raise RuntimeError("Не вказано object відео і немає кадрів у frames_obj/")
    if bg is None and not os.listdir(params["frames_dir_bg"]):
        raise RuntimeError("Не вказано background відео і немає кадрів у frames_bg/")
    process_video(obj, bg)
