"""Local objective CV & physical metrics + visualization artifacts for 3 scenarios:
- small_target: VOC/YOLO box parser, local boundary color/sharpness/noise/SCR/shadow metrics,
  annotated overview + zoomed ROI strip, crop diversity.
- weather_edit: paired/unpaired structure preservation (SSIM, edge alignment), target ROI
  retention, dark-channel haze/fog depth gradient, luminance/contrast shifts.
- infrared: real-IR reference distribution profiling, monochrome purity, STD/SF/AG/entropy,
  Wasserstein intensity distance, cross-modal edge alignment, NMI, pseudo-grayscale leak
  detection, salient/ROI SCR & TBR, and cross-modal edge overlay visualization.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.stats import wasserstein_distance

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class BBox:
    name: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def w(self) -> int:
        return max(1, self.xmax - self.xmin)

    @property
    def h(self) -> int:
        return max(1, self.ymax - self.ymin)

    @property
    def area(self) -> int:
        return self.w * self.h


def list_images(directory: Path) -> list[Path]:
    if not directory or not directory.exists():
        return []
    return sorted(
        [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: p.name.lower(),
    )


def load_image_bgr(path: Path) -> np.ndarray:
    """Windows Chinese-path-safe OpenCV BGR reader."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        pil = Image.open(path).convert("RGB")
        img = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return img


def save_image_jpg(img_bgr: np.ndarray, out_path: Path, quality: int = 90) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        buf.tofile(str(out_path))
    else:
        Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).save(out_path, quality=quality)


def bgr_to_pil(img_bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))


def parse_annotations(image_path: Path, img_w: int, img_h: int, xml_dir: Path | None = None) -> list[BBox]:
    """Read Pascal VOC .xml (same folder or xml_dir) or YOLO .txt boxes if present."""
    candidates: list[Path] = []
    if xml_dir and xml_dir.exists():
        candidates.append(xml_dir / f"{image_path.stem}.xml")
    candidates.append(image_path.with_suffix(".xml"))

    for xml_path in candidates:
        if xml_path.exists():
            return _parse_voc_xml(xml_path, img_w, img_h)

    txt_path = image_path.with_suffix(".txt")
    if txt_path.exists():
        boxes = _parse_yolo_txt(txt_path, img_w, img_h)
        if boxes:
            return boxes
    return []


def _parse_voc_xml(xml_path: Path, img_w: int, img_h: int) -> list[BBox]:
    boxes: list[BBox] = []
    try:
        raw = xml_path.read_bytes()
        root = ET.fromstring(raw)
    except Exception:  # noqa: BLE001
        return boxes

    for obj in root.findall("object"):
        name = (obj.findtext("name") or "object").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            xmin = max(0, min(img_w - 1, int(round(float(bb.findtext("xmin", "0"))))))
            ymin = max(0, min(img_h - 1, int(round(float(bb.findtext("ymin", "0"))))))
            xmax = max(xmin + 1, min(img_w, int(round(float(bb.findtext("xmax", "1"))))))
            ymax = max(ymin + 1, min(img_h, int(round(float(bb.findtext("ymax", "1"))))))
            boxes.append(BBox(name=name, xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax))
        except ValueError:
            continue
    return boxes


def _parse_yolo_txt(txt_path: Path, img_w: int, img_h: int) -> list[BBox]:
    boxes: list[BBox] = []
    try:
        lines = txt_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:  # noqa: BLE001
        return boxes
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls_id = parts[0]
            cx, cy, bw, bh = map(float, parts[1:5])
            if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
                continue
            xmin = max(0, int(round((cx - bw / 2) * img_w)))
            ymin = max(0, int(round((cy - bh / 2) * img_h)))
            xmax = min(img_w, max(xmin + 1, int(round((cx + bw / 2) * img_w))))
            ymax = min(img_h, max(ymin + 1, int(round((cy + bh / 2) * img_h))))
            boxes.append(BBox(name=f"cls_{cls_id}", xmin=xmin, ymin=ymin, xmax=xmax, ymax=ymax))
        except ValueError:
            continue
    return boxes


def compute_ssim_gray(a: np.ndarray, b: np.ndarray) -> float:
    """Fast standard windowed SSIM on uint8/float32 grayscale images."""
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(a, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(b, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(a * a, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(b * b, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(a * b, (11, 11), 1.5) - mu1_mu2
    num = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return float(np.clip(np.mean(num / np.maximum(den, 1e-12)), -1.0, 1.0))


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        b = cv2.resize(b, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse < 1e-9:
        return 60.0
    return float(min(60.0, 20.0 * math.log10(255.0 / math.sqrt(mse))))


def compute_spatial_frequency(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    rf = float(np.sqrt(np.mean(np.diff(g, axis=1) ** 2))) if g.shape[1] > 1 else 0.0
    cf = float(np.sqrt(np.mean(np.diff(g, axis=0) ** 2))) if g.shape[0] > 1 else 0.0
    return float(math.hypot(rf, cf))


def compute_avg_gradient(gray: np.ndarray) -> float:
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return float(np.mean(np.hypot(gx, gy)))


def compute_entropy(gray: np.ndarray) -> float:
    hist = cv2.calcHist([gray.astype(np.uint8)], [0], None, [256], [0, 256]).ravel()
    p = hist / max(float(hist.sum()), 1.0)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def compute_nmi(g1: np.ndarray, g2: np.ndarray, bins: int = 32) -> float:
    if g1.shape != g2.shape:
        g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_AREA)
    h2d, _, _ = np.histogram2d(g1.ravel(), g2.ravel(), bins=bins, range=[[0, 255], [0, 255]])
    total = h2d.sum()
    if total <= 0:
        return 0.0
    pxy = h2d / total
    px = pxy.sum(axis=1)
    py = pxy.sum(axis=0)
    hx = float(-np.sum(px[px > 0] * np.log2(px[px > 0])))
    hy = float(-np.sum(py[py > 0] * np.log2(py[py > 0])))
    hxy = float(-np.sum(pxy[pxy > 0] * np.log2(pxy[pxy > 0])))
    if hxy <= 1e-9:
        return 0.0
    return float((hx + hy) / hxy - 1.0)


def compute_edge_alignment(g1: np.ndarray, g2: np.ndarray, tol_px: int = 5, pct: float = 85.0) -> tuple[float, np.ndarray, np.ndarray]:
    if g1.shape != g2.shape:
        g2 = cv2.resize(g2, (g1.shape[1], g1.shape[0]), interpolation=cv2.INTER_AREA)
    f1, f2 = g1.astype(np.float32), g2.astype(np.float32)
    m1 = np.hypot(cv2.Sobel(f1, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f1, cv2.CV_32F, 0, 1, ksize=3))
    m2 = np.hypot(cv2.Sobel(f2, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(f2, cv2.CV_32F, 0, 1, ksize=3))
    e1 = m1 > max(float(np.percentile(m1, pct)), 12.0)
    e2 = m2 > max(float(np.percentile(m2, pct)), 12.0)
    ksize = max(3, tol_px | 1)
    kernel = np.ones((ksize, ksize), np.uint8)
    e1_d = cv2.dilate(e1.astype(np.uint8), kernel) > 0
    e2_d = cv2.dilate(e2.astype(np.uint8), kernel) > 0
    p1 = float((e1 & e2_d).sum() / max(int(e1.sum()), 1))
    p2 = float((e2 & e1_d).sum() / max(int(e2.sum()), 1))
    return 0.5 * (p1 + p2), e1, e2


def _clamp_score(val: float) -> float:
    return round(float(np.clip(val, 0.0, 100.0)), 1)


def _crop_feature_vec(crop_bgr: np.ndarray) -> np.ndarray:
    """Compact deterministic Lab + gradient orientation descriptor for crop diversity."""
    resized = cv2.resize(crop_bgr, (48, 48), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    hists = [cv2.calcHist([lab], [c], None, [12], [0, 256]).ravel() for c in range(3)]
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0
    oh, _ = np.histogram(ang, bins=12, range=(0, 180), weights=mag)
    vec = np.concatenate(hists + [oh]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-6)


# ---------------------------------------------------------------------------
# Scenario 1: Small Target Synthesis
# ---------------------------------------------------------------------------

def _analyze_dark_halo(gray: np.ndarray, b: BBox, bg_med: float, bg_std: float) -> dict[str, Any]:
    """Distinguish artificial 360-degree paste/inpaint dark rims ('黑边/光晕') from natural one-sided cast shadows.

    Physics intuition:
    - Real sunlight casts a shadow on ONE side of an object -> high angular resultant length R_dir (~0.55-0.95)
      and few opposite-side dark sector pairs (opp_pairs <= 2/6).
    - Cutout/paste/inpaint black-edge artifacts wrap around MULTIPLE/OPPOSITE sides of the silhouette
      (including the sunlit flank and barrel) -> high sector coverage (>=9/12), high opp_pairs (>=3/6),
      and low R_dir (<0.50).
    """
    h, w = gray.shape[:2]
    # Use a wider context patch so background dark structures (concrete drainage trenches, road curbs,
    # building shadows) that continue out to the outer patch border can be topologically pruned,
    # keeping ONLY dark halos/shadows localized around the target silhouette!
    pad = max(16, int(round(max(b.w, b.h) * 0.22)))
    px1, py1 = max(0, b.xmin - pad), max(0, b.ymin - pad)
    px2, py2 = min(w, b.xmax + pad), min(h, b.ymax + pad)
    ext = gray[py1:py2, px1:px2]

    ex1, ey1 = max(0, b.xmin - 4), max(0, b.ymin - 4)
    ex2, ey2 = min(w, b.xmax + 4), min(h, b.ymax + 4)
    ix1, iy1 = ex1 - px1, ey1 - py1
    ix2, iy2 = ex2 - px1, ey2 - py1
    roi = ext[iy1:iy2, ix1:ix2]
    if roi.size < 25:
        return {
            "dark_halo_index": 0.0,
            "dark_frac": 0.0,
            "covered_sectors": 0,
            "opp_pairs": 0,
            "shadow_dir_r": 1.0,
            "rim_contrast": 0.0,
        }

    obj_body = float(np.percentile(roi, 68))
    dark_thr = min(bg_med - max(1.6 * bg_std, 26.0), obj_body - 30.0, 88.0)
    ext_dark = cv2.morphologyEx((ext < dark_thr).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))

    # Topologically prune background dark components that reach the far outer border (e.g. concrete trench / road curb)
    _, cc_labels = cv2.connectedComponents(ext_dark)
    border_lbls = (
        set(np.unique(cc_labels[0, :]))
        | set(np.unique(cc_labels[-1, :]))
        | set(np.unique(cc_labels[:, 0]))
        | set(np.unique(cc_labels[:, -1]))
    )
    border_lbls.discard(0)
    if border_lbls:
        clean_ext = ext_dark.copy()
        for bl in border_lbls:
            clean_ext[cc_labels == bl] = 0
    else:
        clean_ext = ext_dark

    dark_u8 = clean_ext[iy1:iy2, ix1:ix2]

    dil = cv2.dilate(dark_u8, np.ones((7, 7), np.uint8)) - dark_u8
    neighbor_lum = float(np.mean(roi[dil > 0])) if np.any(dil > 0) else bg_med
    dark_lum = float(np.mean(roi[dark_u8 > 0])) if np.any(dark_u8 > 0) else neighbor_lum
    rim_contrast = max(0.0, neighbor_lum - dark_lum)

    ys, xs = np.nonzero(dark_u8)
    dark_frac = float(len(ys) / max(roi.size, 1))
    cy, cx = roi.shape[0] / 2.0, roi.shape[1] / 2.0

    if len(ys) >= 12:
        angs = (np.degrees(np.arctan2(ys - cy, xs - cx)) + 360.0) % 360.0
        sec, _ = np.histogram(angs, bins=12, range=(0, 360))
        min_pts = max(3, int(len(ys) * 0.025))
        covered = int(np.sum(sec >= min_pts))
        opp_pairs = sum(1 for k in range(6) if sec[k] >= min_pts and sec[k + 6] >= min_pts)
        rad = np.radians(angs)
        r_dir = float(np.hypot(np.mean(np.cos(rad)), np.mean(np.sin(rad))))
    else:
        covered = 0
        opp_pairs = 0
        r_dir = 1.0

    # Gate strongly on multi-sided/opposite surround so legitimate one-sided shadows (opp<=2, high R) stay low
    if opp_pairs >= 4 and covered >= 10:
        surround_gate = 1.35
    elif opp_pairs >= 3 and covered >= 9:
        surround_gate = 0.85 if r_dir < 0.45 else 0.55
    elif opp_pairs >= 2 and covered >= 8 and r_dir < 0.42:
        surround_gate = 0.45
    else:
        surround_gate = 0.12

    wrap_factor = (covered / 12.0) * 0.45 + (opp_pairs / 6.0) * 0.55
    iso_factor = max(0.0, 1.0 - r_dir)
    raw_halo = (
        dark_frac
        * 560.0
        * (0.35 + wrap_factor)
        * (0.30 + iso_factor)
        * min(rim_contrast / 48.0, 1.45)
        * surround_gate
    )
    halo_index = float(np.clip(raw_halo, 0.0, 100.0))

    return {
        "dark_halo_index": round(halo_index, 1),
        "dark_frac": round(dark_frac, 3),
        "covered_sectors": covered,
        "opp_pairs": opp_pairs,
        "shadow_dir_r": round(r_dir, 2),
        "rim_contrast": round(rim_contrast, 1),
    }


def _weighted_non_null(dim_scores: dict[str, float | None], weights: dict[str, float]) -> float:
    """Compute weighted mean over measured (non-None) dimensions + single-dim catastrophic floor cap."""
    pairs = [(float(dim_scores[k]), float(weights[k])) for k in weights if dim_scores.get(k) is not None]
    if not pairs:
        return 0.0
    total = sum(v * w for v, w in pairs)
    w_sum = sum(w for _, w in pairs)
    avg = total / max(w_sum, 1e-6)
    min_v = min(v for v, _ in pairs)
    if min_v < 55.0:
        avg = min(avg, min_v + 16.0)
    return round(float(np.clip(avg, 0.0, 100.0)), 1)


def evaluate_small_target_cv(
    img_path: Path,
    visuals_dir: Path,
    xml_dir: Path | None = None,
    source_bg_path: Path | None = None,
) -> dict[str, Any]:
    img_bgr = load_image_bgr(img_path)
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    abs_lap = np.abs(lap)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    noise_map = np.abs(gray - blur)
    grad_mag = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))

    # Scene shadow baseline (bottom 15% darkest pixels)
    scene_shadow_thr = float(np.percentile(gray, 15))

    boxes = parse_annotations(img_path, w, h, xml_dir=xml_dir)
    # Pre-compute intra-image sibling scale reference (for near-nadir satellite views)
    diags = [math.hypot(b.w, b.h) for b in boxes]
    med_diag = float(np.median(diags)) if len(diags) >= 2 else 0.0

    obj_metrics: list[dict[str, Any]] = []
    crop_vecs: list[np.ndarray] = []

    sm_weights = {
        "placement_rationality": 0.25,
        "lighting_shadow": 0.20,
        "scale_perspective": 0.15,
        "edge_blending": 0.20,
        "target_integrity": 0.20,
    }

    for idx, b in enumerate(boxes, 1):
        pad_x = max(14, int(round(b.w * 0.45)))
        pad_y = max(14, int(round(b.h * 0.45)))
        ox1, oy1 = max(0, b.xmin - pad_x), max(0, b.ymin - pad_y)
        ox2, oy2 = min(w, b.xmax + pad_x), min(h, b.ymax + pad_y)

        # Build exterior background ring mask around the box
        outer_h, outer_w = oy2 - oy1, ox2 - ox1
        ring_mask = np.ones((outer_h, outer_w), dtype=bool)
        ix1, iy1 = b.xmin - ox1, b.ymin - oy1
        ix2, iy2 = b.xmax - ox1, b.ymax - oy1
        ring_mask[iy1:iy2, ix1:ix2] = False

        inner_roi_lab = lab[b.ymin:b.ymax, b.xmin:b.xmax]
        outer_roi_lab = lab[oy1:oy2, ox1:ox2]
        inner_gray = gray[b.ymin:b.ymax, b.xmin:b.xmax]
        outer_gray = gray[oy1:oy2, ox1:ox2]
        inner_abs_lap = abs_lap[b.ymin:b.ymax, b.xmin:b.xmax]

        bg_pixels_lab = outer_roi_lab[ring_mask]
        bg_pixels_gray = outer_gray[ring_mask]
        if bg_pixels_gray.size < 10:
            bg_pixels_gray = gray.ravel()
            bg_pixels_lab = lab.reshape(-1, 3)

        bg_med_gray = float(np.median(bg_pixels_gray))
        bg_std_gray = float(np.std(bg_pixels_gray))
        bg_mean_lab = bg_pixels_lab.mean(axis=0)
        bg_abs_lap = float(np.mean(abs_lap[oy1:oy2, ox1:ox2][ring_mask])) if ring_mask.any() else float(np.mean(abs_lap))

        # Contour-aware foreground separation (handles rotated targets inside rectangular BBox)
        lab_dist_map = np.linalg.norm(inner_roi_lab - bg_mean_lab[None, None, :], axis=2)
        fg_thr = max(10.0, float(np.percentile(lab_dist_map, 60)))
        fg_mask = (lab_dist_map >= fg_thr).astype(np.uint8)
        fg_bool = fg_mask > 0
        if not fg_bool.any():
            fg_bool = np.ones_like(inner_gray, dtype=bool)
            fg_mask = fg_bool.astype(np.uint8)

        seam_band = cv2.dilate(fg_mask, np.ones((7, 7), np.uint8)) - cv2.erode(fg_mask, np.ones((3, 3), np.uint8))
        seam_bool = seam_band > 0
        contour_lab_gap = float(np.mean(lab_dist_map[seam_bool])) if seam_bool.sum() >= 8 else float(np.mean(lab_dist_map))

        # 1) Dark halo / black-rim cutout artifact detector
        halo = _analyze_dark_halo(gray, b, bg_med_gray, bg_std_gray)
        halo_idx = halo["dark_halo_index"]
        r_dir = halo["shadow_dir_r"]
        dark_frac = halo["dark_frac"]

        # 2) Bright/jagged matting fringe detector:
        # Compare contour seam Laplacian against BOTH background AND object interior (seam_to_int)
        # so a clean sharp target on a smooth/blurry apron (seam/int ~ 1.0) is NOT double-counted as matting fuzz!
        outer_seam = cv2.dilate(fg_mask, np.ones((9, 9), np.uint8)) - cv2.dilate(fg_mask, np.ones((3, 3), np.uint8))
        outer_seam_bool = outer_seam > 0
        int_clarity = float(np.mean(inner_abs_lap[fg_bool]))
        seam_lap = float(np.mean(inner_abs_lap[seam_bool])) if seam_bool.sum() >= 8 else int_clarity
        oseam_lap = float(np.mean(inner_abs_lap[outer_seam_bool])) if outer_seam_bool.sum() >= 8 else bg_abs_lap
        seam_fringe_ratio = seam_lap / max(bg_abs_lap, 1.5)
        seam_to_int = seam_lap / max(int_clarity, 2.0)
        oseam_to_bg = oseam_lap / max(bg_abs_lap, 1.5)

        bg_p92 = float(np.percentile(bg_pixels_gray, 92))
        bright_thr = max(bg_p92 + 20.0, float(np.percentile(inner_gray, 80)) + 18.0, 188.0)
        # Prune bright background painted lines/stripes connected to the outer patch border (e.g. roundabout hatching)
        ext_bright = (outer_gray > bright_thr).astype(np.uint8)
        _, bcc_lbl = cv2.connectedComponents(ext_bright)
        b_border = (
            set(np.unique(bcc_lbl[0, :]))
            | set(np.unique(bcc_lbl[-1, :]))
            | set(np.unique(bcc_lbl[:, 0]))
            | set(np.unique(bcc_lbl[:, -1]))
        )
        b_border.discard(0)
        clean_bright_ext = ext_bright.copy()
        for bl in b_border:
            clean_bright_ext[bcc_lbl == bl] = 0
        inner_clean_bright = clean_bright_ext[iy1:iy2, ix1:ix2] > 0
        bright_seam_frac = float(np.mean(inner_clean_bright & seam_bool))

        # True jagged matting halo wraps around the target body (high seam/int >= 1.28 AND high outer_seam/bg >= 2.6)
        if seam_to_int >= 1.28 and oseam_to_bg >= 2.6:
            fringe_from_seam = min(100.0, (seam_to_int - 1.20) * 120.0 + max(0.0, oseam_to_bg - 2.6) * 18.0)
        else:
            fringe_from_seam = 0.0
        fringe_from_white = min(75.0, bright_seam_frac * 3500.0) if (seam_to_int >= 1.22 and oseam_to_bg >= 2.4) else 0.0
        bright_fringe_index = float(np.clip(max(fringe_from_seam, fringe_from_white) + 0.30 * min(fringe_from_seam, fringe_from_white), 0.0, 100.0))

        # 3) Sharpness, gradient cliff & noise ratio
        inner_lap_std = float(np.std(lap[b.ymin:b.ymax, b.xmin:b.xmax]))
        outer_lap_std = float(np.std(lap[oy1:oy2, ox1:ox2][ring_mask])) if ring_mask.any() else float(np.std(lap))
        sharpness_ratio = inner_lap_std / max(outer_lap_std, 1.0)

        inner_grad95 = float(np.percentile(grad_mag[b.ymin:b.ymax, b.xmin:b.xmax], 95))
        outer_grad95 = float(np.percentile(grad_mag[oy1:oy2, ox1:ox2][ring_mask], 95)) if ring_mask.any() else float(np.percentile(grad_mag, 95))
        grad95_ratio = inner_grad95 / max(outer_grad95, 1.0)

        inner_noise = float(np.mean(noise_map[b.ymin:b.ymax, b.xmin:b.xmax]))
        outer_noise = float(np.mean(noise_map[oy1:oy2, ox1:ox2][ring_mask])) if ring_mask.any() else float(np.mean(noise_map))
        noise_ratio = inner_noise / max(outer_noise, 0.5)

        # 4) Exposure & color-temperature clash (body sunlit luminance & Lab chromatic shift vs local bg)
        fg_p75_lum = float(np.percentile(inner_gray[fg_bool], 75))
        body_delta_l = fg_p75_lum - bg_med_gray
        fg_ab = inner_roi_lab[fg_bool][:, 1:3].mean(axis=0)
        bg_ab = bg_pixels_lab[:, 1:3].mean(axis=0)
        delta_ab = float(np.linalg.norm(fg_ab - bg_ab))

        # 5) Internal structural clarity & box truncation (fixes SCR camouflage false positive!)
        fg_contrast_p90 = float(np.percentile(lab_dist_map, 90))
        local_scr = float(abs(float(inner_gray.mean()) - float(bg_pixels_gray.mean())) / max(bg_std_gray, 3.0))
        shadow_ratio = float(np.mean(bg_pixels_gray < scene_shadow_thr))

        # Border touch truncation proxy: fraction of BBox 1px border that sits on strong foreground
        bh_i, bw_i = fg_bool.shape
        if bh_i >= 6 and bw_i >= 6:
            border_pixels = np.concatenate([fg_bool[0, :], fg_bool[-1, :], fg_bool[1:-1, 0], fg_bool[1:-1, -1]])
            border_touch = float(np.mean(border_pixels))
        else:
            border_touch = 0.0

        # =====================================================================
        # Per-object 5-dimension objective scoring (ZERO fake constants!)
        # =====================================================================

        # --- Dim 4: edge_blending ---
        # Severity hierarchy matching human perception:
        #   Severe 360-deg black halo (e.g. 000009 #2)  <<  jagged matting fringe (000007 #3)  <<  pure sharpness gap (000005 #1)
        log_sharp_dev = abs(math.log2(max(sharpness_ratio, 0.1)))
        sharp_score = _clamp_score(max(45.0, 100.0 - max(0.0, log_sharp_dev - 0.60) * 24.0 - max(0.0, grad95_ratio - 2.6) * 5.0))
        log_noise_dev = abs(math.log2(max(noise_ratio, 0.1)))
        noise_score = _clamp_score(max(48.0, 100.0 - max(0.0, log_noise_dev - 0.55) * 26.0))
        halo_score = _clamp_score(100.0 - halo_idx * 0.85)
        fringe_score = _clamp_score(100.0 - bright_fringe_index * 0.72)

        blend_avg = 0.38 * halo_score + 0.28 * fringe_score + 0.22 * sharp_score + 0.12 * noise_score
        blend_min = min(halo_score, fringe_score, sharp_score)
        dim_edge_blending = _clamp_score(0.40 * blend_avg + 0.60 * blend_min)
        if halo_idx >= 65.0:
            # Severe full-surround black outline is an unmistakable cutout failure -> drop strictly below pure sharpness gaps
            dim_edge_blending = min(dim_edge_blending, _clamp_score(max(12.0, 30.0 - (halo_idx - 65.0) * 0.40)))
        elif bright_fringe_index >= 60.0:
            dim_edge_blending = min(dim_edge_blending, _clamp_score(max(24.0, 44.0 - (bright_fringe_index - 60.0) * 0.40)))

        # --- Dim 2: lighting_shadow (no blind 90+ bonus; checks dark halo + exposure/color-temp clash) ---
        exposure_pen = 0.0
        if bg_med_gray < 115.0 and body_delta_l > 42.0:
            # Bright sunlit target pasted on dark/cold/shadowed ground (e.g. 000007 desert tank on dark factory)
            exposure_pen += min(28.0, (body_delta_l - 42.0) * 0.62)
        if delta_ab > 6.0:
            exposure_pen += min(16.0, (delta_ab - 6.0) * 3.0)

        if halo_idx >= 50.0:
            # Surround black outline masquerading as shadow
            dim_lighting_shadow = _clamp_score(58.0 - (halo_idx - 50.0) * 0.50 - exposure_pen * 0.5)
        elif shadow_ratio < 0.025 and dark_frac < 0.015:
            # Missing shadow completely
            dim_lighting_shadow = _clamp_score(62.0 - exposure_pen)
        else:
            # Honest CV ceiling ~82 because scene-wide sun-direction consistency requires VLM verification
            mild_halo_pen = halo_idx * 0.35
            dir_bonus = 4.0 if (dark_frac >= 0.02 and r_dir >= 0.58) else 0.0
            dim_lighting_shadow = _clamp_score(78.0 + dir_bonus - mild_halo_pen - exposure_pen)

        # --- Dim 5: target_integrity (internal clarity + non-empty + non-truncated; NO low-SCR false positive!) ---
        if int_clarity < 4.5 and fg_contrast_p90 < 14.0:
            # Box appears almost empty / blank background
            dim_target_integrity = 25.0
        else:
            # Clear internal texture (normal satellite target has int_clarity ~18-50; blurry smear < 10)
            clarity_score = _clamp_score(92.0 if int_clarity >= 14.0 else (45.0 + int_clarity * 3.3))
            trunc_pen = max(0.0, (border_touch - 0.55) * 45.0)
            fringe_integrity_pen = max(0.0, (bright_fringe_index - 55.0) * 0.25)
            halo_integrity_pen = max(0.0, (halo_idx - 65.0) * 0.22)
            dim_target_integrity = _clamp_score(clarity_score - trunc_pen - fringe_integrity_pen - halo_integrity_pen)

        # --- Dim 3: scale_perspective (ONLY scores when objective geometric/intra-image anomaly occurs; else None = 待VLM!) ---
        area_pct = 100.0 * b.area / max(w * h, 1)
        aspect = max(b.w / max(b.h, 1), b.h / max(b.w, 1))
        diag = math.hypot(b.w, b.h)
        sibling_ratio = (max(diag / med_diag, med_diag / diag) if med_diag > 1.0 else 1.0)
        scale_anomalies: list[str] = []
        scale_pen = 0.0
        if b.w < 16 or b.h < 16 or area_pct < 0.04:
            scale_pen += 28.0
            scale_anomalies.append("目标过小")
        if area_pct > 2.2:
            scale_pen += min(34.0, 14.0 + (area_pct - 2.2) * 14.0)
            scale_anomalies.append("疑似尺度偏大")
        if sibling_ratio >= 1.85:
            scale_pen += min(30.0, (sibling_ratio - 1.7) * 24.0)
            scale_anomalies.append("同图尺寸不一致")
        if aspect > 4.5:
            scale_pen += 14.0
        dim_scale_perspective: float | None = _clamp_score(82.0 - scale_pen) if scale_pen > 0.0 else None

        # --- Dim 1: placement_rationality (pure semantic dimension -> None in pure CV, never fake 83.0!) ---
        dim_placement: float | None = None

        obj_dim_cv: dict[str, float | None] = {
            "placement_rationality": dim_placement,
            "lighting_shadow": dim_lighting_shadow,
            "scale_perspective": dim_scale_perspective,
            "edge_blending": dim_edge_blending,
            "target_integrity": dim_target_integrity,
        }
        obj_cv_score = _weighted_non_null(obj_dim_cv, sm_weights)

        # Per-object defect flags
        obj_flags: list[str] = []
        if halo_idx >= 55.0:
            obj_flags.append("黑边/轮廓光晕")
        elif halo_idx >= 30.0:
            obj_flags.append("贴图边缘光晕")
        if bright_fringe_index >= 58.0 or (bright_seam_frac >= 0.015 and seam_to_int >= 1.25 and oseam_to_bg >= 2.4):
            obj_flags.append("白边/抠图毛刺")
        if sharpness_ratio > 3.6 or sharpness_ratio < 0.35 or grad95_ratio > 3.2:
            obj_flags.append("锐度噪点断层")
        if exposure_pen >= 12.0:
            obj_flags.append("光照色温冲突")
        if shadow_ratio < 0.025 and dark_frac < 0.015:
            obj_flags.append("缺失阴影")
        if int_clarity < 4.5 and fg_contrast_p90 < 14.0:
            obj_flags.append("框内漏目标")
        elif int_clarity < 9.0:
            obj_flags.append("目标畸变模糊")
        if border_touch > 0.65:
            obj_flags.append("目标边缘截断")
        if scale_pen >= 18.0:
            obj_flags.append("尺度比例失调")

        if "黑边/轮廓光晕" in obj_flags or "框内漏目标" in obj_flags:
            obj_cv_score = min(obj_cv_score, 60.0)
        elif "白边/抠图毛刺" in obj_flags:
            obj_cv_score = min(obj_cv_score, 64.0)

        crop_vecs.append(_crop_feature_vec(img_bgr[b.ymin:b.ymax, b.xmin:b.xmax]))
        obj_metrics.append(
            {
                "index": idx,
                "name": b.name,
                "xmin": b.xmin,
                "ymin": b.ymin,
                "xmax": b.xmax,
                "ymax": b.ymax,
                "w": b.w,
                "h": b.h,
                "area_ratio_pct": round(area_pct, 3),
                "sibling_scale_ratio": round(sibling_ratio, 2),
                "dark_halo_index": halo_idx,
                "halo_sectors": f"{halo['covered_sectors']}/12",
                "halo_opp_pairs": f"{halo['opp_pairs']}/6",
                "shadow_dir_r": r_dir,
                "bright_fringe_index": round(bright_fringe_index, 1),
                "seam_fringe_ratio": round(seam_fringe_ratio, 2),
                "bright_seam_frac": round(bright_seam_frac, 4),
                "body_delta_l": round(body_delta_l, 1),
                "delta_ab": round(delta_ab, 1),
                "internal_clarity": round(int_clarity, 1),
                "border_touch": round(border_touch, 2),
                "boundary_color_gap": round(contour_lab_gap, 2),
                "sharpness_ratio": round(sharpness_ratio, 2),
                "grad95_ratio": round(grad95_ratio, 2),
                "noise_ratio": round(noise_ratio, 2),
                "local_scr": round(local_scr, 2),
                "shadow_ratio": round(shadow_ratio, 3),
                "obj_cv_score": obj_cv_score,
                "cv_dim_scores": obj_dim_cv,
                "dim_scores": dict(obj_dim_cv),
                "defect_tags": obj_flags,
            }
        )

    # Optional clean-background comparison (non-masked PSNR/SSIM)
    bg_psnr: float | None = None
    bg_ssim: float | None = None
    if source_bg_path and source_bg_path.exists():
        src_bgr = load_image_bgr(source_bg_path)
        if src_bgr.shape[:2] != (h, w):
            src_bgr = cv2.resize(src_bgr, (w, h), interpolation=cv2.INTER_AREA)
        mask = np.ones((h, w), dtype=bool)
        for b in boxes:
            mask[b.ymin:b.ymax, b.xmin:b.xmax] = False
        if mask.any():
            mse = float(np.mean((img_bgr[mask].astype(np.float64) - src_bgr[mask].astype(np.float64)) ** 2))
            bg_psnr = 60.0 if mse < 1e-9 else round(min(60.0, 20.0 * math.log10(255.0 / math.sqrt(mse))), 2)
            bg_ssim = round(compute_ssim_gray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)), 4)

    # Aggregate image-level CV scores using weakest-link (bucket effect): 0.55*mean + 0.45*min over measured dims
    defect_flags: list[str] = []
    if obj_metrics:
        for o in obj_metrics:
            for t in o["defect_tags"]:
                if t not in defect_flags:
                    defect_flags.append(t)

        dim_keys = list(sm_weights.keys())
        dim_cv: dict[str, float | None] = {}
        for dk in dim_keys:
            vals = [float(o["cv_dim_scores"][dk]) for o in obj_metrics if o["cv_dim_scores"].get(dk) is not None]
            dim_cv[dk] = _clamp_score(0.55 * float(np.mean(vals)) + 0.45 * float(np.min(vals))) if vals else None

        obj_scores = [o["obj_cv_score"] for o in obj_metrics]
        cv_overall = round(0.55 * float(np.mean(obj_scores)) + 0.45 * float(np.min(obj_scores)), 1)

        gap_mean = float(np.mean([o["boundary_color_gap"] for o in obj_metrics]))
        sharp_max = float(np.max([o["sharpness_ratio"] for o in obj_metrics]))
        halo_max = float(np.max([o["dark_halo_index"] for o in obj_metrics]))
        fringe_max = float(np.max([o["bright_fringe_index"] for o in obj_metrics]))
        clarity_min = float(np.min([o["internal_clarity"] for o in obj_metrics]))
    else:
        gap_mean = sharp_max = halo_max = fringe_max = clarity_min = 0.0
        defect_flags.append("缺少标注框")
        global_sharp = float(np.std(lap))
        base = _clamp_score(min(80.0, 48.0 + global_sharp * 0.85))
        dim_cv = {
            "placement_rationality": None,
            "lighting_shadow": None,
            "scale_perspective": None,
            "edge_blending": base,
            "target_integrity": base,
        }
        cv_overall = base

    # Build visuals:
    # 1) Per-target unbiased dual-image VLM pairs (single-target overview + 3.8x wide-context crop with outer corner brackets)
    # 2) Individual high-res display crops (visuals/<stem>_obj<i>.jpg) for spacious vertical gallery inspection
    # 3) Scored overview & composite crop strip saved to visuals/ (re-rendered with final fused scores in evaluator.py)
    stem = img_path.stem
    annotated_rel = f"visuals/{stem}_annotated.jpg"
    crops_rel = f"visuals/{stem}_crops.jpg" if boxes else ""

    vlm_overview = _render_small_target_overview(img_bgr, boxes, obj_metrics, blind=True)
    annotated_img = _render_small_target_overview(img_bgr, boxes, obj_metrics, blind=False)
    save_image_jpg(annotated_img, visuals_dir / f"{stem}_annotated.jpg", quality=88)

    vlm_crops_pil: Image.Image | None = None
    vlm_object_pairs: list[tuple[int, list[Image.Image]]] = []
    if boxes:
        vlm_crops = _render_small_target_crops(img_bgr, boxes, obj_metrics, blind=True)
        vlm_crops_pil = bgr_to_pil(vlm_crops)
        crops_bgr = _render_small_target_crops(img_bgr, boxes, obj_metrics, blind=False)
        save_image_jpg(crops_bgr, visuals_dir / f"{stem}_crops.jpg", quality=90)
        for b, m in zip(boxes, obj_metrics):
            oidx = int(m["index"])
            obj_rel = f"visuals/{stem}_obj{oidx}.jpg"
            m["crop_visual"] = obj_rel
            disp_crop = _render_single_object_display_crop(img_bgr, b, m, size=360)
            save_image_jpg(disp_crop, visuals_dir / f"{stem}_obj{oidx}.jpg", quality=92)
            ov_p, ctx_p = _render_small_target_vlm_pair(img_bgr, b)
            vlm_object_pairs.append((oidx, [bgr_to_pil(ov_p), bgr_to_pil(ctx_p)]))

    return {
        "cv_overall": cv_overall,
        "dim_cv_scores": dim_cv,
        "defect_flags": defect_flags,
        "objects": obj_metrics,
        "object_count": len(obj_metrics),
        "raw_metrics": {
            "image_size": f"{w}x{h}",
            "object_count": len(obj_metrics),
            "dark_halo_index_max": round(halo_max, 1),
            "bright_fringe_index_max": round(fringe_max, 1),
            "sharpness_ratio_max": round(sharp_max, 2),
            "internal_clarity_min": round(clarity_min, 1),
            "boundary_color_gap_mean": round(gap_mean, 2),
            "bg_psnr": bg_psnr,
            "bg_ssim": bg_ssim,
        },
        "visuals": {
            "primary": annotated_rel,
            "secondary": crops_rel,
            "mode": "small_target_dual",
        },
        "_vlm_images": [bgr_to_pil(vlm_overview)] + ([vlm_crops_pil] if vlm_crops_pil is not None else []),
        "_vlm_object_pairs": vlm_object_pairs,
        "_crop_vecs": crop_vecs,
    }


def rerender_small_target_visuals(img_path: Path, visuals_dir: Path, objects_out: list[dict[str, Any]]) -> None:
    """Re-draw overview, composite strip & individual high-res target crops using final fused VLM+CV scores."""
    if not objects_out:
        return
    img_bgr = load_image_bgr(img_path)
    boxes = [
        BBox(name=str(o.get("name", "obj")), xmin=int(o["xmin"]), ymin=int(o["ymin"]), xmax=int(o["xmax"]), ymax=int(o["ymax"]))
        for o in objects_out
    ]
    stem = img_path.stem
    save_image_jpg(_render_small_target_overview(img_bgr, boxes, objects_out, blind=False), visuals_dir / f"{stem}_annotated.jpg", quality=88)
    save_image_jpg(_render_small_target_crops(img_bgr, boxes, objects_out, blind=False), visuals_dir / f"{stem}_crops.jpg", quality=90)
    for b, m in zip(boxes, objects_out):
        oidx = int(m["index"])
        m["crop_visual"] = f"visuals/{stem}_obj{oidx}.jpg"
        save_image_jpg(_render_single_object_display_crop(img_bgr, b, m, size=360), visuals_dir / f"{stem}_obj{oidx}.jpg", quality=92)


def _verdict_bgr_color(m: dict[str, Any]) -> tuple[int, int, int]:
    sc = float(m.get("final_score", m.get("obj_cv_score", 0.0)))
    verdict = m.get("verdict")
    if verdict == "PASS":
        return (56, 200, 100)
    if verdict == "WARN":
        return (40, 175, 245)
    if verdict == "FAIL":
        return (55, 65, 235)
    tags = set(m.get("defect_tags", []))
    has_severe = bool(tags & {"黑边/轮廓光晕", "白边/抠图毛刺", "框内漏目标", "放置不合理"})
    return (56, 200, 100) if (sc >= 80 and not has_severe) else ((40, 175, 245) if (sc >= 65 and not has_severe) else (55, 65, 235))


def _render_small_target_vlm_pair(img_bgr: np.ndarray, box: BBox) -> tuple[np.ndarray, np.ndarray]:
    """Render unbiased per-target VLM pair: (1) full overview marking ONLY this box, (2) 512x512 3.8x context crop with outer corner brackets."""
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = box.xmin, box.ymin, box.xmax, box.ymax
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)

    ov = img_bgr.copy()
    pad_box = 8
    bx1, by1 = max(0, x1 - pad_box), max(0, y1 - pad_box)
    bx2, by2 = min(w - 1, x2 + pad_box), min(h - 1, y2 + pad_box)
    cv2.rectangle(ov, (bx1, by1), (bx2, by2), (0, 255, 255), 3)
    cv2.rectangle(ov, (max(0, bx1 - 3), max(0, by1 - 3)), (min(w - 1, bx2 + 3), min(h - 1, by2 + 3)), (0, 40, 255), 2)

    side = max(int(max(bw, bh) * 3.8), 380)
    side = min(side, min(w, h))
    sx1 = max(0, min(w - side, int(round(cx - side / 2.0))))
    sy1 = max(0, min(h - side, int(round(cy - side / 2.0))))
    crop = img_bgr[sy1 : sy1 + side, sx1 : sx1 + side].copy()
    scale = 512.0 / max(side, 1)
    crop512 = cv2.resize(crop, (512, 512), interpolation=cv2.INTER_CUBIC)
    rx1 = int(round((x1 - sx1) * scale))
    ry1 = int(round((y1 - sy1) * scale))
    rx2 = int(round((x2 - sx1) * scale))
    ry2 = int(round((y2 - sy1) * scale))
    ox1, oy1 = max(2, rx1 - 10), max(2, ry1 - 10)
    ox2, oy2 = min(509, rx2 + 10), min(509, ry2 + 10)
    arm = 16
    for px, py, dx, dy in ((ox1, oy1, 1, 1), (ox2, oy1, -1, 1), (ox1, oy2, 1, -1), (ox2, oy2, -1, -1)):
        cv2.line(crop512, (px, py), (px + dx * arm, py), (0, 255, 255), 2)
        cv2.line(crop512, (px, py), (px, py + dy * arm), (0, 255, 255), 2)
    return ov, crop512


def _render_single_object_display_crop(
    img_bgr: np.ndarray,
    box: BBox,
    m: dict[str, Any],
    size: int = 360,
) -> np.ndarray:
    """High-res individual target zoom crop with outward-offset corner brackets so target border/halo is 100% unobscured."""
    h, w = img_bgr.shape[:2]
    cx, cy = (box.xmin + box.xmax) / 2.0, (box.ymin + box.ymax) / 2.0
    side = max(int(round(max(box.w, box.h) * 2.5)), 140)
    side = min(side, min(w, h))
    sx1 = max(0, min(w - side, int(round(cx - side / 2.0))))
    sy1 = max(0, min(h - side, int(round(cy - side / 2.0))))
    patch = img_bgr[sy1 : sy1 + side, sx1 : sx1 + side].copy()
    zoomed = cv2.resize(patch, (size, size), interpolation=cv2.INTER_CUBIC)
    scale = size / max(side, 1)
    rx1 = int(round((box.xmin - sx1) * scale))
    ry1 = int(round((box.ymin - sy1) * scale))
    rx2 = int(round((box.xmax - sx1) * scale))
    ry2 = int(round((box.ymax - sy1) * scale))
    ox1, oy1 = max(4, rx1 - 8), max(4, ry1 - 8)
    ox2, oy2 = min(size - 5, rx2 + 8), min(size - 5, ry2 + 8)
    col = _verdict_bgr_color(m)
    arm = 16
    for px, py, dx, dy in ((ox1, oy1, 1, 1), (ox2, oy1, -1, 1), (ox1, oy2, 1, -1), (ox2, oy2, -1, -1)):
        cv2.line(zoomed, (px, py), (px + dx * arm, py), col, 2, cv2.LINE_AA)
        cv2.line(zoomed, (px, py), (px, py + dy * arm), col, 2, cv2.LINE_AA)
    return zoomed


def _render_small_target_overview(
    img_bgr: np.ndarray,
    boxes: list[BBox],
    obj_metrics: list[dict[str, Any]],
    blind: bool = False,
) -> np.ndarray:
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 420)))
    for b, m in zip(boxes, obj_metrics):
        if blind:
            color = (60, 80, 245)  # Neutral uniform red-orange marker for unbiased VLM inspection
            label = f"#{m['index']} {b.name}"
        else:
            sc = float(m.get("final_score", m.get("obj_cv_score", 0.0)))
            verdict = m.get("verdict")
            if verdict == "PASS":
                color = (56, 200, 100)
            elif verdict == "WARN":
                color = (40, 175, 245)
            elif verdict == "FAIL":
                color = (55, 65, 235)
            else:
                tags = set(m.get("defect_tags", []))
                has_severe = bool(tags & {"黑边/轮廓光晕", "白边/抠图毛刺", "框内漏目标"})
                color = (56, 200, 100) if (sc >= 80 and not has_severe) else ((40, 175, 245) if (sc >= 65 and not has_severe) else (55, 65, 235))
            label = f"#{m['index']} {b.name} ({sc:.0f})"
        cv2.rectangle(canvas, (b.xmin, b.ymin), (b.xmax, b.ymax), color, thickness)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
        ty = max(th + 8, b.ymin - 4)
        cv2.rectangle(canvas, (b.xmin, ty - th - 6), (b.xmin + tw + 8, ty + 2), color, -1)
        cv2.putText(canvas, label, (b.xmin + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def _render_small_target_crops(
    img_bgr: np.ndarray,
    boxes: list[BBox],
    obj_metrics: list[dict[str, Any]],
    blind: bool = False,
) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    tile = 256
    header_h = 34
    cols = min(len(boxes), 3)
    rows = math.ceil(len(boxes) / cols)
    grid = np.full((rows * (tile + header_h), cols * tile, 3), 24, dtype=np.uint8)

    for i, (b, m) in enumerate(zip(boxes, obj_metrics)):
        r, c = divmod(i, cols)
        cx, cy = (b.xmin + b.xmax) / 2.0, (b.ymin + b.ymax) / 2.0
        span = max(b.w, b.h) * 2.2
        span = max(span, 96.0)
        x1 = int(round(cx - span / 2))
        y1 = int(round(cy - span / 2))
        x2 = int(round(cx + span / 2))
        y2 = int(round(cy + span / 2))

        x1_c, y1_c = max(0, x1), max(0, y1)
        x2_c, y2_c = min(w, x2), min(h, y2)
        patch = img_bgr[y1_c:y2_c, x1_c:x2_c].copy()
        ph, pw = patch.shape[:2]
        if ph <= 0 or pw <= 0:
            continue
        bx1, by1 = b.xmin - x1_c, b.ymin - y1_c
        bx2, by2 = b.xmax - x1_c, b.ymax - y1_c
        scale_x, scale_y = tile / pw, tile / ph
        zoomed = cv2.resize(patch, (tile, tile), interpolation=cv2.INTER_CUBIC)
        zx1, zy1 = int(round(bx1 * scale_x)), int(round(by1 * scale_y))
        zx2, zy2 = int(round(bx2 * scale_x)), int(round(by2 * scale_y))
        cv2.rectangle(zoomed, (zx1, zy1), (zx2, zy2), (70, 90, 255), 2)

        y0 = r * (tile + header_h)
        x0 = c * tile
        grid[y0 : y0 + header_h, x0 : x0 + tile] = (34, 38, 48)
        if blind:
            title = f"#{m['index']} {b.name} ({b.w}x{b.h}px)"
        else:
            sc = float(m.get("final_score", m.get("obj_cv_score", 0.0)))
            prefix = "S" if m.get("vlm_score") is not None else "CV"
            title = f"#{m['index']} {b.name} {b.w}x{b.h} {prefix}:{sc:.1f}"
        cv2.putText(grid, title[:33], (x0 + 6, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (235, 240, 248), 1, cv2.LINE_AA)
        grid[y0 + header_h : y0 + header_h + tile, x0 : x0 + tile] = zoomed
        cv2.rectangle(grid, (x0, y0), (x0 + tile - 1, y0 + header_h + tile - 1), (62, 70, 86), 1)
    return grid


def compute_crop_diversity(all_vecs: list[np.ndarray]) -> float | None:
    if len(all_vecs) < 2:
        return None
    mat = np.stack(all_vecs[:300], axis=0)
    sim = mat @ mat.T
    tri = sim[np.triu_indices(len(mat), k=1)]
    # Cosine distance average in [0, 1] -> scaled to 0-100 diversity index
    mean_dist = float(np.mean(1.0 - np.clip(tri, -1.0, 1.0)))
    return round(min(100.0, mean_dist * 220.0), 1)


# ---------------------------------------------------------------------------
# Scenario 2: Weather Editing
# ---------------------------------------------------------------------------

def _dark_channel(img_bgr: np.ndarray, patch: int = 15) -> np.ndarray:
    min_c = np.min(img_bgr, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch, patch))
    return cv2.erode(min_c, kernel)


def evaluate_weather_edit_cv(
    edited_path: Path,
    visuals_dir: Path,
    target_weather: str = "大雾",
    source_path: Path | None = None,
    xml_dir: Path | None = None,
) -> dict[str, Any]:
    ed_bgr = load_image_bgr(edited_path)
    h, w = ed_bgr.shape[:2]
    ed_gray = cv2.cvtColor(ed_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ed_hsv = cv2.cvtColor(ed_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    ed_dc_map = _dark_channel(ed_bgr)
    ed_dc = float(np.mean(ed_dc_map))
    ed_lum = float(ed_gray.mean())
    ed_std = float(ed_gray.std())
    ed_sat = float(ed_hsv[:, :, 1].mean())

    has_source = bool(source_path and source_path.exists())
    boxes = parse_annotations(source_path if has_source and source_path else edited_path, w, h, xml_dir=xml_dir)

    defect_flags: list[str] = []
    edge_pres = 0.0
    struct_ssim = 0.0
    lum_shift = 0.0
    dc_shift = 0.0
    sat_shift = 0.0
    fog_depth_diff: float | None = None
    target_ret_cv: float | None = None
    vlm_imgs: list[Image.Image] = []

    stem = edited_path.stem
    ed_rel = f"visuals/{stem}_edited.jpg"
    save_image_jpg(ed_bgr, visuals_dir / f"{stem}_edited.jpg", quality=88)

    src_rel = ""
    diff_rel = ""

    if has_source and source_path:
        src_bgr = load_image_bgr(source_path)
        if src_bgr.shape[:2] != (h, w):
            src_bgr = cv2.resize(src_bgr, (w, h), interpolation=cv2.INTER_AREA)
        src_gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        src_hsv = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        src_dc_map = _dark_channel(src_bgr)
        src_dc = float(np.mean(src_dc_map))

        edge_pres, e_src, e_ed = compute_edge_alignment(src_gray, ed_gray, tol_px=4, pct=85.0)
        struct_ssim = compute_ssim_gray(src_gray, ed_gray)
        lum_shift = ed_lum - float(src_gray.mean())
        dc_shift = ed_dc - src_dc
        sat_shift = ed_sat - float(src_hsv[:, :, 1].mean())
        # Compare top-third vs bottom-third dark-channel increment to distinguish depth-aware fog from uniform white veil
        top_dc_inc = float(np.mean(ed_dc_map[: h // 3, :])) - float(np.mean(src_dc_map[: h // 3, :]))
        bot_dc_inc = float(np.mean(ed_dc_map[2 * h // 3 :, :])) - float(np.mean(src_dc_map[2 * h // 3 :, :]))
        fog_depth_diff = top_dc_inc - bot_dc_inc

        if boxes:
            roi_scores = []
            for b in boxes:
                sg = src_gray[b.ymin:b.ymax, b.xmin:b.xmax]
                eg = ed_gray[b.ymin:b.ymax, b.xmin:b.xmax]
                if sg.size >= 16:
                    re, _, _ = compute_edge_alignment(sg, eg, tol_px=3, pct=75.0)
                    roi_scores.append(re)
            if roi_scores:
                target_ret_cv = round(float(np.mean(roi_scores)) * 100.0, 1)

        src_rel = f"visuals/{stem}_source.jpg"
        diff_rel = f"visuals/{stem}_edge_diff.jpg"
        save_image_jpg(src_bgr, visuals_dir / f"{stem}_source.jpg", quality=88)
        overlay = _render_edge_overlay(ed_gray, e_src, e_ed)
        save_image_jpg(overlay, visuals_dir / f"{stem}_edge_diff.jpg", quality=88)
        vlm_imgs = [bgr_to_pil(src_bgr), bgr_to_pil(ed_bgr)]
    else:
        vlm_imgs = [bgr_to_pil(ed_bgr)]

    # Weather-specific objective heuristics
    tw = target_weather.lower()
    if any(k in tw for k in ["雾", "霾", "fog", "haze", "mist"]):
        weather_cv = _clamp_score(55.0 + min(max(dc_shift if has_source else ed_dc - 45.0, 0.0), 65.0) * 0.65)
        if has_source and fog_depth_diff is not None:
            if dc_shift > 14.0 and abs(fog_depth_diff) < 3.5:
                defect_flags.append("均匀滤镜感")
                phys_cv = 52.0
            elif fog_depth_diff > 4.0:
                phys_cv = _clamp_score(78.0 + min(fog_depth_diff, 25.0) * 0.5)
            else:
                phys_cv = 66.0
        else:
            top_std = float(ed_gray[: h // 3, :].std())
            bot_std = float(ed_gray[2 * h // 3 :, :].std())
            phys_cv = _clamp_score(80.0 if bot_std > top_std * 1.05 else 64.0)
        if has_source and dc_shift < 5.0 and abs(lum_shift) < 4.0:
            defect_flags.append("天气未生效")
    elif any(k in tw for k in ["夜", "暗", "night", "dark"]):
        weather_cv = _clamp_score(50.0 + min(max(-(lum_shift if has_source else ed_lum - 125.0), 0.0), 90.0) * 0.55)
        phys_cv = _clamp_score(84.0 if ed_lum < 95.0 else 56.0)
        if has_source and lum_shift > -10.0:
            defect_flags.append("天气未生效")
    elif any(k in tw for k in ["雪", "snow"]):
        bright_ratio = float(np.mean(ed_gray > 185))
        weather_cv = _clamp_score(52.0 + min(bright_ratio * 140.0, 44.0))
        phys_cv = _clamp_score(82.0 if ed_sat < 95.0 else 66.0)
    else:
        delta_mag = abs(lum_shift) * 0.5 + abs(sat_shift) * 0.6 + abs(dc_shift) * 0.4
        weather_cv = _clamp_score(56.0 + min(delta_mag, 55.0) * 0.72) if has_source else None
        phys_cv = _clamp_score(80.0 if 25.0 <= ed_std <= 78.0 else 62.0)
        if has_source and delta_mag < 4.5:
            defect_flags.append("天气未生效")

    struct_cv: float | None = None
    ret_cv: float | None = None
    if has_source:
        struct_cv = _clamp_score(edge_pres * 115.0)
        ret_cv = target_ret_cv if target_ret_cv is not None else _clamp_score(0.6 * struct_cv + 0.4 * max(0.0, struct_ssim * 100.0))
        if edge_pres < 0.48:
            defect_flags.append("背景结构变形")
        if ret_cv < 55.0:
            defect_flags.append("前景目标丢失")

    clean_cv = _clamp_score(84.0 if 18.0 <= ed_std <= 82.0 else 62.0)
    dim_cv: dict[str, float | None] = {
        "weather_fidelity": weather_cv,
        "physical_realism": phys_cv,
        "structure_preservation": struct_cv,
        "target_retention": ret_cv,
        "visual_cleanliness": clean_cv,
    }
    w_weights = {
        "weather_fidelity": 0.25,
        "physical_realism": 0.20,
        "structure_preservation": 0.20,
        "target_retention": 0.25,
        "visual_cleanliness": 0.10,
    }
    cv_overall = _weighted_non_null(dim_cv, w_weights)

    return {
        "cv_overall": cv_overall,
        "dim_cv_scores": dim_cv,
        "defect_flags": defect_flags,
        "objects": [{"index": i + 1, "name": b.name, "xmin": b.xmin, "ymin": b.ymin, "xmax": b.xmax, "ymax": b.ymax} for i, b in enumerate(boxes)],
        "object_count": len(boxes),
        "raw_metrics": {
            "image_size": f"{w}x{h}",
            "target_weather": target_weather,
            "has_source": has_source,
            "edge_preservation": round(edge_pres, 3) if has_source else None,
            "structure_ssim": round(struct_ssim, 3) if has_source else None,
            "target_retention_cv": target_ret_cv,
            "luminance_shift": round(lum_shift, 2) if has_source else None,
            "dark_channel_mean": round(ed_dc, 2),
            "dark_channel_shift": round(dc_shift, 2) if has_source else None,
            "fog_depth_diff": round(fog_depth_diff, 2) if fog_depth_diff is not None else None,
            "edited_std": round(ed_std, 2),
        },
        "visuals": {
            "primary": ed_rel,
            "source": src_rel,
            "secondary": diff_rel,
            "mode": "before_after" if has_source else "single",
        },
        "_vlm_images": vlm_imgs,
    }


# ---------------------------------------------------------------------------
# Scenario 3: Visible-to-Infrared Translation
# ---------------------------------------------------------------------------

def build_infrared_ref_profile(ref_dir: Path | None, max_samples: int = 120) -> dict[str, Any]:
    """Compute real thermal reference statistics from ref_dir (e.g., infrared_new)."""
    default_profile: dict[str, Any] = {
        "source": "built-in real LWIR prior (infrared_new baseline)",
        "sample_count": 0,
        "mean_med": 90.2,
        "mean_iqr": [73.5, 102.2],
        "std_med": 50.5,
        "std_iqr": [43.6, 61.6],
        "sf_med": 4.8,
        "sf_iqr": [2.7, 8.5],
        "ag_med": 2.3,
        "entropy_med": 6.8,
        "hist_64": None,
        "sample_paths": [],
    }
    if not ref_dir or not ref_dir.exists():
        return default_profile

    imgs = list_images(ref_dir)
    if not imgs:
        return default_profile

    step = max(1, len(imgs) // max_samples)
    chosen = imgs[::step][:max_samples]
    means, stds, sfs, ags, ents = [], [], [], [], []
    hists = []
    for p in chosen:
        bgr = load_image_bgr(p)
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gf = g.astype(np.float32)
        means.append(float(gf.mean()))
        stds.append(float(gf.std()))
        sfs.append(compute_spatial_frequency(gf))
        ags.append(compute_avg_gradient(gf))
        ents.append(compute_entropy(g))
        h64 = cv2.calcHist([g], [0], None, [64], [0, 256]).ravel()
        hists.append(h64 / max(float(h64.sum()), 1.0))

    avg_hist = np.mean(hists, axis=0).tolist()
    sample_picks = [chosen[i] for i in np.linspace(0, len(chosen) - 1, min(4, len(chosen)), dtype=int)]
    return {
        "source": str(ref_dir),
        "sample_count": len(chosen),
        "mean_med": round(float(np.median(means)), 2),
        "mean_iqr": [round(float(np.percentile(means, 25)), 2), round(float(np.percentile(means, 75)), 2)],
        "std_med": round(float(np.median(stds)), 2),
        "std_iqr": [round(float(np.percentile(stds, 25)), 2), round(float(np.percentile(stds, 75)), 2)],
        "sf_med": round(float(np.median(sfs)), 2),
        "sf_iqr": [round(float(np.percentile(sfs, 25)), 2), round(float(np.percentile(sfs, 75)), 2)],
        "ag_med": round(float(np.median(ags)), 2),
        "entropy_med": round(float(np.median(ents)), 2),
        "hist_64": avg_hist,
        "sample_paths": [str(p) for p in sample_picks],
    }


def render_ir_reference_strip(sample_paths: list[str], out_path: Path | None = None) -> Image.Image | None:
    if not sample_paths:
        return None
    tiles = []
    for sp in sample_paths[:4]:
        p = Path(sp)
        if not p.exists():
            continue
        bgr = load_image_bgr(p)
        tiles.append(cv2.resize(bgr, (320, 256), interpolation=cv2.INTER_AREA))
    if not tiles:
        return None
    while len(tiles) < 4 and len(tiles) > 1:
        tiles.append(np.zeros_like(tiles[0]))
    if len(tiles) == 1:
        grid = tiles[0]
    else:
        top = np.hstack(tiles[:2])
        bot = np.hstack(tiles[2:4])
        grid = np.vstack([top, bot])
    if out_path:
        save_image_jpg(grid, out_path, quality=85)
    return bgr_to_pil(grid)


def _render_edge_overlay(base_gray: np.ndarray, e_vis: np.ndarray, e_ir: np.ndarray) -> np.ndarray:
    """Cyan = source/visible edge, Amber = IR/edited edge, White/Green = aligned edges."""
    g = np.clip(base_gray * 0.55, 0, 255).astype(np.uint8)
    vis = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    both = e_vis & e_ir
    only_v = e_vis & (~e_ir)
    only_i = e_ir & (~e_vis)
    vis[only_v] = (235, 210, 60)   # Cyan-ish BGR
    vis[only_i] = (60, 145, 255)   # Orange-Amber BGR
    vis[both] = (120, 250, 140)    # Bright Mint Green = aligned!
    return vis


def evaluate_infrared_cv(
    ir_path: Path,
    visuals_dir: Path,
    ref_profile: dict[str, Any],
    visible_path: Path | None = None,
    xml_dir: Path | None = None,
    ref_strip_pil: Image.Image | None = None,
) -> dict[str, Any]:
    ir_bgr = load_image_bgr(ir_path)
    h, w = ir_bgr.shape[:2]
    b_ch, g_ch, r_ch = cv2.split(ir_bgr)
    chroma_diff = float(
        np.mean(
            np.abs(r_ch.astype(np.float32) - g_ch.astype(np.float32))
            + np.abs(g_ch.astype(np.float32) - b_ch.astype(np.float32))
        )
    )

    ir_gray_u8 = cv2.cvtColor(ir_bgr, cv2.COLOR_BGR2GRAY)
    ir_gray = ir_gray_u8.astype(np.float32)
    ir_mean = float(ir_gray.mean())
    ir_std = float(ir_gray.std())
    ir_sf = compute_spatial_frequency(ir_gray)
    ir_ag = compute_avg_gradient(ir_gray)
    ir_ent = compute_entropy(ir_gray_u8)

    # Histogram Wasserstein distance against real IR reference
    bins_centers = np.linspace(2.0, 254.0, 64)
    ir_hist = cv2.calcHist([ir_gray_u8], [0], None, [64], [0, 256]).ravel()
    ir_hist = ir_hist / max(float(ir_hist.sum()), 1.0)
    ref_hist = ref_profile.get("hist_64")
    if ref_hist is not None:
        hist_wd = float(wasserstein_distance(bins_centers, bins_centers, ir_hist, np.asarray(ref_hist, dtype=np.float64)))
    else:
        hist_wd = abs(ir_mean - ref_profile["mean_med"])

    # Hotspot SCR / TBR (either from annotated boxes or top-5% salient thermal regions)
    boxes = parse_annotations(ir_path, w, h, xml_dir=xml_dir)
    if not boxes and visible_path and visible_path.exists():
        boxes = parse_annotations(visible_path, w, h, xml_dir=xml_dir)

    if boxes:
        scrs, tbrs = [], []
        for b in boxes:
            pad_x, pad_y = max(12, b.w // 2), max(12, b.h // 2)
            ox1, oy1 = max(0, b.xmin - pad_x), max(0, b.ymin - pad_y)
            ox2, oy2 = min(w, b.xmax + pad_x), min(h, b.ymax + pad_y)
            ring = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
            ring[b.ymin - oy1 : b.ymax - oy1, b.xmin - ox1 : b.xmax - ox1] = False
            t_px = ir_gray[b.ymin:b.ymax, b.xmin:b.xmax]
            b_px = ir_gray[oy1:oy2, ox1:ox2][ring]
            if b_px.size > 5:
                scrs.append(abs(float(t_px.mean()) - float(b_px.mean())) / max(float(b_px.std()), 3.0))
                tbrs.append(float(t_px.mean() + 1.0) / max(float(b_px.mean() + 1.0), 1.0))
        target_scr = float(np.mean(scrs)) if scrs else 0.0
        target_tbr = float(np.mean(tbrs)) if tbrs else 1.0
    else:
        # Unannotated fallback: top-4% hot regions vs global background
        thr_hi = float(np.percentile(ir_gray, 96))
        hot_px = ir_gray[ir_gray >= thr_hi]
        bg_px = ir_gray[ir_gray < thr_hi]
        target_scr = float(abs(float(hot_px.mean()) - float(bg_px.mean())) / max(float(bg_px.std()), 3.0))
        target_tbr = float((float(hot_px.mean()) + 1.0) / max(float(bg_px.mean()) + 1.0, 1.0))

    # Cross-modal comparison with paired visible image
    has_visible = bool(visible_path and visible_path.exists())
    edge_align: float | None = None
    nmi_val: float | None = None
    vis_ir_corr: float | None = None
    vis_ir_ssim: float | None = None
    sf_ratio: float | None = None
    pseudo_gray_risk = "未知(无配对可见光)"
    pseudo_gray_score = 82.0  # higher = cleaner (less pseudo-gray leak)

    stem = ir_path.stem
    ir_rel = f"visuals/{stem}_infrared.jpg"
    save_image_jpg(ir_bgr, visuals_dir / f"{stem}_infrared.jpg", quality=90)
    vis_rel = ""
    overlay_rel = ""
    vlm_imgs: list[Image.Image] = []

    defect_flags: list[str] = []

    if has_visible and visible_path:
        vis_bgr = load_image_bgr(visible_path)
        if vis_bgr.shape[:2] != (h, w):
            vis_bgr = cv2.resize(vis_bgr, (w, h), interpolation=cv2.INTER_AREA)
        vis_gray = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

        edge_align, e_v, e_i = compute_edge_alignment(vis_gray, ir_gray, tol_px=5, pct=85.0)
        nmi_val = compute_nmi(vis_gray, ir_gray)
        v_std_g, i_std_g = float(vis_gray.std()), float(ir_gray.std())
        if v_std_g > 1e-3 and i_std_g > 1e-3:
            vis_ir_corr = float(abs(np.corrcoef(vis_gray.ravel(), ir_gray.ravel())[0, 1]))
        else:
            vis_ir_corr = 0.0
        vis_ir_ssim = compute_ssim_gray(vis_gray, ir_gray)
        vis_sf = compute_spatial_frequency(vis_gray)
        sf_ratio = ir_sf / max(vis_sf, 0.5)

        # Pseudo-grayscale / optical filter leak detector (also catches grayscale + mild blur!)
        if vis_ir_corr > 0.88:
            pseudo_gray_risk = "高风险(疑似可见光灰度/反色滤镜)"
            pseudo_gray_score = 26.0
            defect_flags.append("伪红外灰度滤镜")
        elif vis_ir_corr > 0.82 and vis_ir_ssim > 0.70:
            pseudo_gray_risk = "中风险(光学亮度强泄漏)"
            pseudo_gray_score = 52.0
            defect_flags.append("阴影光学泄漏")
        else:
            pseudo_gray_risk = "低风险(热辐射特征独立)"
            pseudo_gray_score = _clamp_score(95.0 - max(0.0, vis_ir_corr - 0.55) * 65.0)

        vis_rel = f"visuals/{stem}_visible.jpg"
        overlay_rel = f"visuals/{stem}_edge_overlay.jpg"
        save_image_jpg(vis_bgr, visuals_dir / f"{stem}_visible.jpg", quality=88)
        overlay = _render_edge_overlay(ir_gray, e_v, e_i)
        save_image_jpg(overlay, visuals_dir / f"{stem}_edge_overlay.jpg", quality=88)
        vlm_imgs = [bgr_to_pil(vis_bgr), bgr_to_pil(ir_bgr)]
    else:
        vlm_imgs = [bgr_to_pil(ir_bgr)]

    if ref_strip_pil is not None:
        vlm_imgs.append(ref_strip_pil)

    # Hard quality checks & scoring
    if chroma_diff > 4.0:
        defect_flags.append("彩色残留")
    if ir_std < 18.0:
        defect_flags.append("过灰低对比度")
    if has_visible and edge_align is not None and edge_align < 0.42:
        defect_flags.append("几何错位漂移")

    # Sensor realism score relative to real IR reference profile
    chroma_score = _clamp_score(100.0 - chroma_diff * 8.0)
    std_lo, std_hi = ref_profile["std_iqr"]
    std_dev = 0.0 if std_lo * 0.7 <= ir_std <= std_hi * 1.4 else min(abs(ir_std - std_lo * 0.7), abs(ir_std - std_hi * 1.4))
    std_score = _clamp_score(94.0 - std_dev * 1.8)

    sf_lo, sf_hi = ref_profile["sf_iqr"]
    sf_dev = 0.0 if sf_lo * 0.6 <= ir_sf <= sf_hi * 1.6 else min(abs(ir_sf - sf_lo * 0.6), abs(ir_sf - sf_hi * 1.6))
    sf_score = _clamp_score(94.0 - sf_dev * 4.5)

    hist_score = _clamp_score(98.0 - max(0.0, hist_wd - 12.0) * 1.1)
    sensor_cv = _clamp_score(0.30 * chroma_score + 0.25 * std_score + 0.25 * sf_score + 0.20 * hist_score)

    geo_cv: float | None = _clamp_score(edge_align * 122.0) if (has_visible and edge_align is not None) else None
    scr_cv = _clamp_score(92.0 if 1.2 <= target_scr <= 5.5 else (65.0 + min(target_scr, 1.2) * 20.0 if target_scr < 1.2 else max(50.0, 92.0 - (target_scr - 5.5) * 8.0)))
    physics_cv = _clamp_score(0.55 * pseudo_gray_score + 0.25 * hist_score + 0.20 * scr_cv) if has_visible else _clamp_score(0.60 * hist_score + 0.40 * scr_cv)
    no_leak_cv = _clamp_score(0.70 * pseudo_gray_score + 0.30 * chroma_score) if has_visible else chroma_score

    dim_cv: dict[str, float | None] = {
        "thermal_physics": physics_cv,
        "no_optical_leak": no_leak_cv,
        "geometric_alignment": geo_cv,
        "sensor_realism": sensor_cv,
        "target_discriminability": scr_cv,
    }
    ir_weights = {
        "thermal_physics": 0.30,
        "no_optical_leak": 0.20,
        "geometric_alignment": 0.20,
        "sensor_realism": 0.15,
        "target_discriminability": 0.15,
    }
    cv_overall = _weighted_non_null(dim_cv, ir_weights)

    return {
        "cv_overall": cv_overall,
        "dim_cv_scores": dim_cv,
        "defect_flags": defect_flags,
        "objects": [{"index": i + 1, "name": b.name, "xmin": b.xmin, "ymin": b.ymin, "xmax": b.xmax, "ymax": b.ymax} for i, b in enumerate(boxes)],
        "object_count": len(boxes),
        "raw_metrics": {
            "image_size": f"{w}x{h}",
            "has_visible": has_visible,
            "chroma_diff": round(chroma_diff, 3),
            "ir_mean": round(ir_mean, 2),
            "ir_std": round(ir_std, 2),
            "spatial_freq": round(ir_sf, 2),
            "avg_gradient": round(ir_ag, 2),
            "entropy": round(ir_ent, 2),
            "ref_hist_wasserstein": round(hist_wd, 2),
            "target_scr": round(target_scr, 2),
            "target_tbr": round(target_tbr, 2),
            "edge_alignment": round(edge_align, 3) if edge_align is not None else None,
            "nmi": round(nmi_val, 3) if nmi_val is not None else None,
            "vis_ir_abs_corr": round(vis_ir_corr, 3) if vis_ir_corr is not None else None,
            "vis_ir_ssim": round(vis_ir_ssim, 3) if vis_ir_ssim is not None else None,
            "sf_ratio": round(sf_ratio, 3) if sf_ratio is not None else None,
            "pseudo_gray_risk": pseudo_gray_risk,
        },
        "visuals": {
            "primary": ir_rel,
            "source": vis_rel,
            "secondary": overlay_rel,
            "mode": "before_after" if has_visible else "single",
        },
        "_vlm_images": vlm_imgs,
    }
