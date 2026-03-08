import argparse
import math
from dataclasses import dataclass
from typing import List, Tuple, Optional, Union

import numpy as np
import cv2


Line = Tuple[int, int, int, int]  # (x1,y1,x2,y2)

# =========================
# 基本几何
# =========================

def normalize_homog(v: np.ndarray) -> np.ndarray:
    """
    归一化齐次三维向量。
    如果 v[2] 不接近于 0，则进行缩放使得 v[2] = 1；否则进行 L2 归一化。
    """

    v = np.asarray(v, dtype=float).reshape(3)
    if np.linalg.norm(v) < 1e-12:
        return v
    if abs(v[2]) > 1e-12:
        return v / v[2]
    return v / (np.linalg.norm(v) + 1e-12)


def line_to_homog(line: Line) -> Optional[np.ndarray]:
    """将线段端点转换为归一化的齐次直线方程 ax+by+c=0，其中 ||(a,b)||=1。"""
    x1, y1, x2, y2 = map(float, line)
    l = np.cross([x1, y1, 1.0], [x2, y2, 1.0])  # (a,b,c)
    n = np.linalg.norm(l[:2])
    if n < 1e-12:
        return None
    return l / n


def line_length(line: Line) -> float:
    x1, y1, x2, y2 = line
    return float(np.hypot(x2 - x1, y2 - y1))


def line_dir_unit(line: Line) -> Optional[np.ndarray]:
    """线段的单位方向向量 (dx,dy)。"""
    x1, y1, x2, y2 = map(float, line)
    dx, dy = x2 - x1, y2 - y1
    n = math.hypot(dx, dy)
    if n < 1e-12:
        return None
    return np.array([dx / n, dy / n], dtype=float)


def line_midpoint(line: Line) -> np.ndarray:
    x1, y1, x2, y2 = map(float, line)
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=float)


def angle_feature_double(line: Line) -> Optional[np.ndarray]:
    """双倍角特征 [cos(2θ), sin(2θ)]，用于方向聚类（对符号不敏感）。"""
    d = line_dir_unit(line)
    if d is None:
        return None
    theta = math.atan2(d[1], d[0])
    return np.array([math.cos(2 * theta), math.sin(2 * theta)], dtype=float)


def cross2d(a: np.ndarray, b: np.ndarray) -> float:
    """2D 叉积（标量）。"""
    return float(a[0] * b[1] - a[1] * b[0])


def error_line_to_vp(line: Line, vp: np.ndarray) -> float:
    """
    角度误差代理：线方向与线中点到 VP 向量之间夹角的正弦值。
    输出范围 [0,1]。越小越好。即使 VP 很远也很稳定。
    """
    vp = np.asarray(vp, dtype=float).reshape(3)
    if abs(vp[2]) < 1e-12:
        # VP 在无穷远处：仅使用方向，如果对齐则视为完美。
        vdir = vp[:2]
        n = np.linalg.norm(vdir)
        if n < 1e-12:
            return 1.0
        vdir = vdir / n
        d = line_dir_unit(line)
        if d is None:
            return 1.0
        return float(abs(cross2d(d, vdir)))
    else:
        vp_xy = vp[:2] / vp[2]
        p = line_midpoint(line)
        v = vp_xy - p
        nv = np.linalg.norm(v)
        if nv < 1e-12:
            return 1.0
        v = v / nv
        d = line_dir_unit(line)
        if d is None:
            return 1.0
        return float(abs(cross2d(d, v)))


# =========================
# 按方向K-Means聚类（3类）
# =========================

def kmeans_orientation(lines: List[Line], k: int = 3, max_iter: int = 60, seed: int = 0):
    """基于双倍角特征的 KMeans 聚类。返回 (线索引的聚类列表, 有效特征的线索引列表)。"""
    feats = []
    idxs = []
    for i, ln in enumerate(lines):
        f = angle_feature_double(ln)
        if f is not None:
            feats.append(f)
            idxs.append(i)
    feats = np.array(feats, dtype=float)

    if len(feats) < k:
        # 特征不足以进行聚类；将所有线放入一个簇中
        return [list(range(len(lines)))], idxs

    rng = np.random.default_rng(seed)
    centers = feats[rng.choice(len(feats), size=k, replace=False)]

    for _ in range(max_iter):
        d2 = ((feats[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = d2.argmin(axis=1)

        new_centers = centers.copy()
        for c in range(k):
            pts = feats[labels == c]
            if len(pts) > 0:
                m = pts.mean(axis=0)
                m = m / (np.linalg.norm(m) + 1e-12)
                new_centers[c] = m
            else:
                new_centers[c] = feats[rng.integers(len(feats))]
        if np.linalg.norm(new_centers - centers) < 1e-6:
            centers = new_centers
            break
        centers = new_centers

    clusters = [[] for _ in range(k)]
    for local_i, lab in enumerate(labels):
        clusters[lab].append(idxs[local_i])

    clusters.sort(key=len, reverse=True)
    return clusters, idxs


# =========================
# 每个簇鲁棒的交点估计
# =========================

def refine_vp_least_squares(lines_subset: List[Line], weights: Optional[List[float]] = None) -> np.ndarray:
    """
    最小化 sum_i w_i (l_i^T v)^2，约束条件 ||v||=1。
    解：M = sum w l l^T 的最小特征向量。
    """
    M = np.zeros((3, 3), dtype=float)
    for i, ln in enumerate(lines_subset):
        l = line_to_homog(ln)
        if l is None:
            continue
        w = 1.0 if weights is None else float(weights[i])
        M += w * np.outer(l, l)

    evals, evecs = np.linalg.eigh(M)
    v = evecs[:, 0]
    return normalize_homog(v)


def ransac_vp_cluster(
    lines_subset: List[Line],
    iter_count: int = 800,
    ang_thresh: float = 0.07,
    min_angle_between: float = 0.10,
    min_inliers: int = 8,
    seed: int = 0,
) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """
    方向簇内的 RANSAC：
    - 采样 2 条线，基于 sin(angle)=|cross(d1,d2)| 剔除近似平行的线
    - 候选 VP = 两条无限直线的交点（齐次叉积）
    - 使用角度误差 < ang_thresh 计算内点数量进行评分
    - 使用线段长度加权对内点进行最小二乘优化
    """
    n = len(lines_subset)
    if n < 2:
        return None, np.zeros(n, dtype=bool)

    rng = np.random.default_rng(seed)

    dirs = []
    for ln in lines_subset:
        d = line_dir_unit(ln)
        if d is None:
            d = np.array([1.0, 0.0])
        dirs.append(d)
    dirs = np.array(dirs, dtype=float)

    best_vp = None
    best_mask = np.zeros(n, dtype=bool)
    best_score = -1

    for _ in range(iter_count):
        i, j = rng.choice(n, 2, replace=False)
        if abs(cross2d(dirs[i], dirs[j])) < min_angle_between:
            continue

        l1 = line_to_homog(lines_subset[i])
        l2 = line_to_homog(lines_subset[j])
        if l1 is None or l2 is None:
            continue

        vp = np.cross(l1, l2)
        if np.linalg.norm(vp) < 1e-12:
            continue
        vp = normalize_homog(vp)

        errs = np.array([error_line_to_vp(ln, vp) for ln in lines_subset], dtype=float)
        mask = errs < ang_thresh
        score = int(mask.sum())

        if score > best_score:
            best_score = score
            best_mask = mask
            best_vp = vp

    if best_vp is None or best_score < min_inliers:
        return None, np.zeros(n, dtype=bool)

    # 使用内点进行最小二乘优化（长度加权）
    inlier_lines = [lines_subset[i] for i in np.where(best_mask)[0]]
    weights = [line_length(ln) for ln in inlier_lines]
    vp_ref = refine_vp_least_squares(inlier_lines, weights=weights)

    # 使用优化后的 VP 重新计算内点
    errs_ref = np.array([error_line_to_vp(ln, vp_ref) for ln in lines_subset], dtype=float)
    mask_ref = errs_ref < ang_thresh

    # 对优化后的内点进行二次优化（增加稳定性）
    inlier_lines2 = [lines_subset[i] for i in np.where(mask_ref)[0]]
    if len(inlier_lines2) >= min_inliers:
        weights2 = [line_length(ln) for ln in inlier_lines2]
        vp_ref2 = refine_vp_least_squares(inlier_lines2, weights=weights2)
        vp_ref = vp_ref2
        errs_ref2 = np.array([error_line_to_vp(ln, vp_ref) for ln in lines_subset], dtype=float)
        mask_ref = errs_ref2 < ang_thresh

    return vp_ref, mask_ref


def find_vanishing_points(
    lines: List[Line],
    num_vps: int = 3,
    seed: int = 0,
    kmeans_iter: int = 60,
    ransac_iter: int = 1500,
    ang_thresh: float = 0.06,
    min_angle_between: float = 0.10,
    min_inliers: int = 15,
) -> Tuple[List[np.ndarray], List[List[Line]]]:
    """
    两阶段：
    1) 按方向聚类成 num_vps 组
    2) 对每个簇进行鲁棒的 VP 估计
    返回：vps（齐次 3 向量列表），clusters（内点线段列表的列表）
    """
    clusters_idx, _ = kmeans_orientation(lines, k=num_vps, max_iter=kmeans_iter, seed=seed)

    vps = []
    clusters = []
    for c in range(min(num_vps, len(clusters_idx))):
        idxs = clusters_idx[c]
        subset = [lines[i] for i in idxs]
        vp, mask = ransac_vp_cluster(
            subset,
            iter_count=ransac_iter,
            ang_thresh=ang_thresh,
            min_angle_between=min_angle_between,
            min_inliers=min_inliers,
            seed=seed + 31 * c,
        )
        if vp is None:
            continue
        inlier_lines = [subset[i] for i in np.where(mask)[0]]
        vps.append(vp)
        clusters.append(inlier_lines)

    return vps, clusters


# =========================
# 直线检测
# =========================

@dataclass
class LineDetectConfig:
    min_length: int = 30


def detect_lines(img_bgr: np.ndarray, cfg: LineDetectConfig) -> List[Line]:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    lines: List[Line] = []
    lsd = cv2.createLineSegmentDetector(0)
    lsd_lines = lsd.detect(gray)[0]
    if lsd_lines is not None:
        for l in lsd_lines.reshape(-1, 4):
            x1, y1, x2, y2 = map(int, map(round, l))
            ln = (x1, y1, x2, y2)
            if line_length(ln) >= cfg.min_length:
                lines.append(ln)

    return lines


# =========================
# 可视化
# =========================

def draw_detected_lines(
    img_bgr: np.ndarray,
    lines: List[Line],
    color_mode: str = "angle",   # "single" 或 "angle"
    single_color: Tuple[int, int, int] = (0, 255, 255),
    thickness: int = 2,
    with_index: bool = False,
    index_step: int = 20,
) -> np.ndarray:
    """
    可视化检测到的线段。
    color_mode:
      - "single": 用 single_color 绘制所有线
      - "angle": 按方向角着色（HSV 色轮）
    """
    out = img_bgr.copy()

    for idx, (x1, y1, x2, y2) in enumerate(lines):
        if color_mode == "single":
            color = single_color
        else:
            # 按角度着色：将 [0, pi) 的 theta 映射到 [0, 179] 的色调（OpenCV HSV）
            dx, dy = (x2 - x1), (y2 - y1)
            theta = math.atan2(dy, dx)  # [-pi, pi]
            theta = theta % math.pi     # [0, pi)
            hue = int((theta / math.pi) * 179)

            hsv = np.uint8([[[hue, 255, 255]]])
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
            color = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

        cv2.line(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        if with_index and (idx % max(1, index_step) == 0):
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            cv2.putText(out, str(idx), (mx, my),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(out, str(idx), (mx, my),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    return out


def draw_kmeans_clusters(
    img_bgr: np.ndarray,
    lines: List[Line],
    clusters: Union[List[List[int]], Tuple[List[List[int]], List[int]]],
    thickness: int = 2,
    fade_unassigned: bool = True,
) -> np.ndarray:
    """
    可视化 KMeans 的方向聚类结果（3个聚类）。

    clusters 可以是：
      - List[List[int]]（期望的索引聚类列表）
      - (List[List[int]], idxs)，即 kmeans_orientation 返回的结果（鲁棒的回退方案）

    """
    # 鲁棒地接收 kmeans_orientation 的原始返回值
    if isinstance(clusters, tuple) and len(clusters) == 2:
        clusters = clusters[0]

    out = img_bgr.copy()

    if fade_unassigned:
        overlay = out.copy()
        overlay[:] = (overlay * 0.35).astype(np.uint8)
        out = cv2.addWeighted(out, 0.4, overlay, 0.6, 0)

    palette = [
        (0, 0, 255),    # red
        (0, 255, 0),    # green
        (255, 0, 0),    # blue
        (0, 255, 255),  # yellow
        (255, 0, 255),  # magenta
        (255, 255, 0),  # cyan
    ]

    for ci, idxs in enumerate(clusters):
        color = palette[ci % len(palette)]
        for idx in idxs:
            x1, y1, x2, y2 = lines[int(idx)]
            cv2.line(out, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        if idxs:
            x1, y1, x2, y2 = lines[int(idxs[0])]
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            label = f"C{ci} ({len(idxs)})"
            cv2.putText(out, label, (mx, my),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 3, cv2.LINE_AA)
            cv2.putText(out, label, (mx, my),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 1, cv2.LINE_AA)

    return out


def color_palette(n: int):
    base = [
        (255, 80, 80),
        (80, 255, 80),
        (80, 80, 255),
        (255, 255, 80),
        (255, 80, 255),
        (80, 255, 255),
    ]
    return [base[i % len(base)] for i in range(n)]


def draw_results(img: np.ndarray, vps: List[np.ndarray], clusters: List[List[Line]]) -> np.ndarray:
    out = img.copy()
    colors = color_palette(max(3, len(clusters)))

    # 绘制聚类的内点线段
    for ci, lines_in_cluster in enumerate(clusters):
        col = colors[ci]
        for (x1, y1, x2, y2) in lines_in_cluster:
            cv2.line(out, (x1, y1), (x2, y2), col, 2, cv2.LINE_AA)

    # 绘制消失点（如果是有限点）
    h, w = out.shape[:2]
    for i, vp in enumerate(vps):
        vp = np.asarray(vp, float).reshape(3)
        col = colors[i]
        if abs(vp[2]) > 1e-12:
            x, y = vp[0] / vp[2], vp[1] / vp[2]
            xi = int(np.clip(round(x), -w * 2, w * 3))
            yi = int(np.clip(round(y), -h * 2, h * 3))
            cv2.circle(out, (xi, yi), 8, col, -1, cv2.LINE_AA)
            cv2.putText(out, f"VP{i+1}", (xi + 10, yi - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
        else:
            vdir = vp[:2]
            n = np.linalg.norm(vdir)
            if n < 1e-12:
                continue
            vdir = vdir / n
            cx, cy = w // 2, h // 2
            scale = int(0.35 * min(w, h))
            x2 = int(cx + vdir[0] * scale)
            y2 = int(cy + vdir[1] * scale)
            cv2.arrowedLine(out, (cx, cy), (x2, y2), col, 3, cv2.LINE_AA, tipLength=0.15)
            cv2.putText(out, f"VP{i+1}(inf)", (cx + 10, cy + 30 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)

    return out


# =========================
# 相机内参：3个正交消失点，自由主点（零倾斜 + 正方形像素）
# =========================

def vp_to_euclidean(vp: np.ndarray) -> np.ndarray:
    """如果是有限点返回 (u,v,1)；如果在无穷远处则抛出异常。"""
    vp = np.asarray(vp, float).reshape(3)
    if abs(vp[2]) < 1e-12:
        raise ValueError("Vanishing point at infinity; cannot use this method directly.")
    return np.array([vp[0] / vp[2], vp[1] / vp[2], 1.0], dtype=float)


def estimate_K_from_3_orthogonal_vps_free_pp(
    vps: List[np.ndarray],
) -> np.ndarray:
    """
    从 3 个正交消失点估计相机内参矩阵 K，假设：
      - 曼哈顿世界：v1、v2、v3 对应的方向两两正交
      - 零倾斜（skew = 0）
      - 像素为正方形：fx = fy = f
      - 主点 (cx, cy) 未知（不假设在图像中心）

    要求 3 个消失点均为有限点（vp[2] != 0）。
    返回 K（3×3）。

    """
    if len(vps) < 3:
        raise ValueError("Need 3 vanishing points.")

    # 转换为 w=1 的欧几里得齐次坐标
    V = []
    for i in range(3):
        vi = np.asarray(vps[i], dtype=float).reshape(3)
        if abs(vi[2]) < 1e-12:
            raise ValueError("A vanishing point is at infinity; this method needs finite VPs.")
        V.append(np.array([vi[0] / vi[2], vi[1] / vi[2], 1.0], dtype=float))

    # 构建线性方程组 A x = 0，其中 x = [a, d, e, f]
    pairs = [(0, 1), (1, 2), (2, 0)]
    A = []
    for i, j in pairs:
        ui, vi2 = V[i][0], V[i][1]
        uj, vj2 = V[j][0], V[j][1]
        A.append([
            ui * uj + vi2 * vj2,  # a
            ui + uj,              # d
            vi2 + vj2,            # e
            1.0                   # f
        ])
    A = np.asarray(A, dtype=float)

    # 使用 SVD 求解 A x = 0（差一个比例因子）
    _, _, VT = np.linalg.svd(A)
    x = VT[-1, :]  # nullspace vector
    a, d, e, f_ = map(float, x)

    # 修正任意比例：强制 a > 0
    if a < 0:
        a, d, e, f_ = -a, -d, -e, -f_

    if a <= 1e-15:
        raise ValueError("Degenerate solution: 'a' is too small. VPs may be unreliable.")

    # 恢复主点
    cx = -d / a
    cy = -e / a

    # 恢复焦距
    f2 = (f_ / a) - (cx * cx + cy * cy)

    if not np.isfinite(f2) or f2 <= 0:
        raise ValueError(
            f"Invalid focal estimate (f^2={f2}). "
            "VPs may be wrong or assumptions violated."
        )

    focal = math.sqrt(float(f2))

    K = np.array([
        [focal, 0.0,   cx],
        [0.0,   focal, cy],
        [0.0,   0.0,   1.0],
    ], dtype=float)
    return K

def imshow_resized(win_name: str, img: np.ndarray, max_w: int = 1280, max_h: int = 720, wait: int = 0):
    """
    将图像在保持纵横比的前提下缩放，使其适配到 (max_w, max_h) 范围内，
    然后使用 WINDOW_AUTOSIZE 显示，以避免任何拉伸变形。
    """
    h, w = img.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)  # never upscale
    if scale < 1.0:
        new_w = int(round(w * scale))
        new_h = int(round(h * scale))
        disp = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    else:
        disp = img

    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)  # key: prevent window stretching
    cv2.imshow(win_name, disp)
    cv2.waitKey(wait)

# =========================
# 主流程
# =========================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="输入图像路径")
    ap.add_argument("--out", default="vp_result.png", help="输出图像路径")
    ap.add_argument("--min_length", type=int, default=20 , help="最小线段长度")
    ap.add_argument("--num_vps", type=int, default=3)
    ap.add_argument("--ang_thresh", type=float, default=0.01, help="内点角度阈值 (sin)")
    ap.add_argument("--min_angle_between", type=float, default=0.02, help="拒绝近似平行的采样对 (sin)")
    ap.add_argument("--ransac_iter", type=int, default=2000)
    ap.add_argument("--min_inliers", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    # 仅用于显示：限制窗口内显示图像的最大尺寸（不会影响保存的输出图）
    ap.add_argument("--disp_w", type=int, default=1400, help="cv2.imshow 的最大显示宽度")
    ap.add_argument("--disp_h", type=int, default=800, help="cv2.imshow 的最大显示高度")
    args = ap.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(args.image)

    cfg = LineDetectConfig(min_length=args.min_length)
    lines = detect_lines(img, cfg)
    if len(lines) < 10:
        print(f"[warn] detected only {len(lines)} lines. Consider lowering --min_length.")
    else:
        print(f"[info] detected {len(lines)} lines")

    # 1) 可视化：LSD 检测结果
    vis_lines = draw_detected_lines(
        img, lines,
        color_mode="angle",  # 或 "single"
        thickness=2,
        with_index=False
    )
    cv2.imwrite("detected_lines.png", vis_lines)
    imshow_resized("LSD detected lines", vis_lines, max_w=args.disp_w, max_h=args.disp_h, wait=0)

    # 2) 可视化：方向 KMeans 聚类（三类）
    clusters0, _ = kmeans_orientation(lines, k=3, max_iter=50, seed=args.seed)  # 正确解包
    vis_clusters = draw_kmeans_clusters(img, lines, clusters0, thickness=2)
    cv2.imwrite("kmeans_clusters.png", vis_clusters)
    imshow_resized("KMeans orientation clusters", vis_clusters, max_w=args.disp_w, max_h=args.disp_h, wait=0)

    # 3) VP 估计 + 可视化
    vps, clusters = find_vanishing_points(
        lines,
        num_vps=args.num_vps,
        seed=args.seed,
        ransac_iter=args.ransac_iter,
        ang_thresh=args.ang_thresh,
        min_angle_between=args.min_angle_between,
        min_inliers=args.min_inliers,
    )

    print(f"[info] found {len(vps)} vanishing points")
    for i, vp in enumerate(vps):
        vp = np.asarray(vp, float).reshape(3)
        if abs(vp[2]) > 1e-12:
            x, y = vp[0] / vp[2], vp[1] / vp[2]
            print(f"  VP{i+1}: ({x:.2f}, {y:.2f})")
        else:
            print(f"  VP{i+1}: at infinity dir=({vp[0]:.3f}, {vp[1]:.3f})")

    out = draw_results(img, vps, clusters)
    cv2.imwrite(args.out, out)
    print(f"[info] wrote {args.out}")

    imshow_resized("VP result", out, max_w=args.disp_w, max_h=args.disp_h, wait=0)

    cv2.destroyAllWindows()

    # 4) 估计 K（自由主点）
    if len(vps) >= 3:
        try:
            K = estimate_K_from_3_orthogonal_vps_free_pp(vps[:3])
            np.set_printoptions(precision=1, suppress=True)
            print("[info] Estimated K:\n", K)
        except Exception as e:
            print("[warn] K estimation failed:", e)
    else:
        print("[warn] Need >=3 VPs to estimate K under Manhattan assumptions.")


if __name__ == "__main__":
    main()