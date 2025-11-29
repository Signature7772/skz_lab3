#!/usr/bin/env python3
"""
detect_triangles_auto.py

Автоматичне пошуку трикутників на реальному фото.
Використовує кілька підходів сегментації та декілька eps для approxPolyDP.
Зберігає annotated_... і mask_... для діагностики.

Запуск:
    python detect_triangles_auto.py path/to/image.jpg --show
або (без аргументу) відкриється діалог вибору файлу.
"""
import cv2
import numpy as np
import argparse
import os
import sys
from tkinter import Tk
from tkinter.filedialog import askopenfilename

def choose_file_dialog():
    Tk().withdraw()
    return askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")])

def to_gray(img):
    if img.ndim == 3 and img.shape[2] >= 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.copy()

def clean_mask(mask, min_area=150, close_iter=1, open_iter=1):
    # ensure binary 0/255
    mask = (mask > 0).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    if close_iter>0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=close_iter)
    if open_iter>0:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=open_iter)
    # fill holes
    h,w = mask.shape
    flood = mask.copy()
    m = np.zeros((h+2,w+2), np.uint8)
    cv2.floodFill(flood, m, (0,0), 255)
    mask = cv2.bitwise_or(mask, cv2.bitwise_not(flood))
    # remove small components
    nb, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for i in range(1, nb):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            out[labels==i] = 255
    return out

def seg_adaptive(gray, **kwargs):
    bs = kwargs.get('blocksize',35)
    C = kwargs.get('C',7)
    bs = bs if bs%2==1 else bs+1
    mask = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, bs, C)
    return mask

def seg_otsu(gray, blur=True):
    g = gray
    if blur:
        g = cv2.GaussianBlur(g,(5,5),0)
    _, mask = cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    return mask

def seg_canny(gray, low=50, high=150):
    edges = cv2.Canny(gray, low, high)
    # dilate edges to close contours
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3))
    filled = cv2.dilate(edges, k, iterations=2)
    # fill holes to produce object masks
    h,w = filled.shape
    flood = filled.copy()
    mask = np.zeros((h+2,w+2), np.uint8)
    cv2.floodFill(flood, mask, (0,0), 255)
    mask = cv2.bitwise_not(flood)
    return mask

def seg_kmeans_color(img, k=2):
    # optional convert to Lab for better separation
    Z = img.reshape((-1,3))
    Z = np.float32(Z)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    labels = labels.flatten()
    # choose cluster with darkest mean L (approx background or foreground) — we will try both
    masks = []
    for cluster_id in range(k):
        mask = (labels==cluster_id).astype(np.uint8).reshape(img.shape[:2]) * 255
        masks.append(mask)
    return masks

def find_contours(mask):
    cnts, _ = cv2.findContours((mask>0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cnts

def try_detect_triangles(contours, min_area=300, dp_eps_list=None, angle_tol_deg=170, allow_collinear=False):
    """
    Для списку контурів: пробуємо різні eps для approxPolyDP.
    Повертає list of results [{'contour', 'approx', 'centroid', 'area', 'perim'}]
    """
    if dp_eps_list is None:
        dp_eps_list = [0.01, 0.02, 0.03, 0.04, 0.06, 0.08]
    found = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim <= 0:
            continue
        for eps_ratio in dp_eps_list:
            eps = eps_ratio * perim
            approx = cv2.approxPolyDP(cnt, eps, True)
            if len(approx) == 3 and cv2.isContourConvex(approx):
                # check angles not almost 180
                pts = approx.reshape(-1,2).astype(np.float32)
                def angle_deg(a,b,c):
                    v1 = a-b; v2 = c-b
                    n1 = np.linalg.norm(v1); n2 = np.linalg.norm(v2)
                    if n1<1e-6 or n2<1e-6: return 180.0
                    cos = np.dot(v1,v2)/(n1*n2); cos = np.clip(cos,-1,1)
                    return np.degrees(np.arccos(cos))
                angles = [angle_deg(pts[(i-1)%3], pts[i], pts[(i+1)%3]) for i in range(3)]
                if (allow_collinear or all(a < angle_tol_deg for a in angles)):
                    M = cv2.moments(cnt)
                    if M['m00']!=0:
                        cx = int(M['m10']/M['m00']); cy=int(M['m01']/M['m00'])
                    else:
                        x,y,w,h = cv2.boundingRect(cnt); cx,cy = x+w//2, y+h//2
                    found.append({'contour':cnt, 'approx':approx.reshape(-1,2), 'centroid':(cx,cy), 'area':area, 'perim':perim, 'eps':eps_ratio})
                    break
    return found

def annotate_and_save(img, triangles, masks_dict, out_prefix, show=False):
    annotated = img.copy()
    # draw all masks small in files for debugging
    for k, m in masks_dict.items():
        fn = f"{out_prefix}mask_{k}.png"
        cv2.imwrite(fn, m)
    # draw annotated
    for t in triangles:
        cnt = t['contour']
        approx = t['approx']
        cx,cy = t['centroid']
        cv2.drawContours(annotated, [cnt], -1, (0,200,0), 2)
        for (x,y) in approx:
            cv2.circle(annotated, (int(x),int(y)), 6, (0,0,255), -1)
        # text size relative to area
        font_scale = float(np.clip(np.sqrt(t['area'])*0.035, 0.6, 3.0))
        th = int(np.clip(np.sqrt(t['area'])*0.02, 1, 6))
        text = "3"
        ts, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, th)
        tx = int(cx - ts[0]/2); ty = int(cy + ts[1]/2)
        cv2.putText(annotated, text, (tx,ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,220,220), th, cv2.LINE_AA)
    out_annot = f"{out_prefix}annotated_{os.path.basename(out_prefix) if out_prefix else 'result'}.png"
    # better: accept out_prefix as filename base; user passed input name to main to build names
    cv2.imwrite(out_annot, annotated)
    if show:
        cv2.imshow("Annotated", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return annotated, out_annot

def pipeline_auto(input_path, out_dir='.', show=False, min_area=300):
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError("Cannot read image")
    base = os.path.splitext(os.path.basename(input_path))[0]
    out_prefix = os.path.join(out_dir, base + "_")
    gray = to_gray(img)
    # try list of segmentation strategies, keep masks for saving
    masks = {}
    # 1 adaptive
    m1 = seg_adaptive(gray, blocksize=35, C=7)
    masks['adaptive'] = clean_mask(m1, min_area=max(50,min_area//4))
    # 2 otsu
    m2 = seg_otsu(gray, blur=True)
    masks['otsu'] = clean_mask(m2, min_area=max(50,min_area//4))
    # 3 canny
    m3 = seg_canny(gray, low=50, high=150)
    masks['canny'] = clean_mask(m3, min_area=max(30,min_area//6))
    # 4 kmeans (color) - try clusters and both clusters as potential foreground
    k_masks = seg_kmeans_color(img, k=2)
    masks['k0'] = clean_mask(k_masks[0], min_area=max(50,min_area//4))
    masks['k1'] = clean_mask(k_masks[1], min_area=max(50,min_area//4))

    # Try each mask in priority order and try to detect triangles
    priority = ['adaptive','otsu','canny','k0','k1']
    all_found = {}
    for key in priority:
        mask = masks[key]
        cv2.imwrite(os.path.join(out_dir, f"{base}_mask_{key}.png"), mask)
        cnts = find_contours(mask)
        found = try_detect_triangles(cnts, min_area=min_area, dp_eps_list=[0.01,0.02,0.03,0.04,0.06], angle_tol_deg=170)
        print(f"[{key}] contours={len(cnts)}, triangles_found={len(found)}")
        if len(found) > 0:
            # annotate and return
            annotated = img.copy()
            for t in found:
                cv2.drawContours(annotated, [t['contour']], -1, (0,200,0), 2)
                for (x,y) in t['approx']:
                    cv2.circle(annotated, (int(x),int(y)), 6, (0,0,255), -1)
                cx,cy = t['centroid']
                font_scale = float(np.clip(np.sqrt(t['area'])*0.035, 0.6, 3.0))
                thickness = int(np.clip(np.sqrt(t['area'])*0.02, 1, 6))
                text = "3"
                ts,_ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                cv2.putText(annotated, text, (int(cx - ts[0]/2), int(cy + ts[1]/2)),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0,220,220), thickness, cv2.LINE_AA)
            out_ann = os.path.join(out_dir, f"{base}_annotated_{key}.png")
            out_mask = os.path.join(out_dir, f"{base}_mask_{key}.png")
            cv2.imwrite(out_ann, annotated)
            print(f"Saved annotated -> {out_ann}, mask -> {out_mask}")
            if show:
                cv2.imshow("Annotated", annotated); cv2.imshow("Mask", mask); cv2.waitKey(0); cv2.destroyAllWindows()
            return annotated, mask, found, key
        all_found[key] = (len(cnts), len(found))
    # if none found, return best mask (one with most contours)
    best_key = max(priority, key=lambda k: all_found[k][0])
    print("No triangles found automatically. Best candidate mask:", best_key)
    if show:
        cv2.imshow("Best mask", masks[best_key]); cv2.imshow("Original", img); cv2.waitKey(0); cv2.destroyAllWindows()
    # save masks for inspection
    for k, m in masks.items():
        cv2.imwrite(os.path.join(out_dir, f"{base}_mask_{k}.png"), m)
    return None, masks[best_key], [], best_key

def main():
    p = argparse.ArgumentParser(description="Auto detect triangles (tries many segmentation methods).")
    p.add_argument("image", nargs='?', help="image path (optional). If omitted, file dialog opens)")
    p.add_argument("--min-area", type=int, default=300, help="min object area px")
    p.add_argument("--show", action='store_true', help="show intermediate images")
    p.add_argument("--outdir", default=".", help="output directory")
    args = p.parse_args()

    if args.image:
        path = args.image
        if not os.path.isfile(path):
            print("File not found:", path); sys.exit(1)
    else:
        path = choose_file_dialog()
        if not path:
            print("No file chosen. Exit."); sys.exit(0)

    annotated, mask, found, key = pipeline_auto(path, out_dir=args.outdir, show=args.show, min_area=args.min_area)
    if found:
        print(f"Triangles detected using mask '{key}': {len(found)}")
        for i,t in enumerate(found,1):
            print(f" {i}: area={t['area']:.1f}, centroid={t['centroid']}, eps={t['eps']}")
    else:
        print("No triangles detected. Saved candidate masks for inspection in output directory.")

if __name__ == "__main__":
    main()
