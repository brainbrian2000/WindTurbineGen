# -*- coding: utf-8 -*-
"""
Rhino 8 Python 腳本：讀取 outputs/blade_geometry.csv 與翼形座標檔 (.dat)，
沿 Z 軸生成 3D 剖面曲線並 Loft 成封閉實體（保弦長後段加厚、真正平直後緣 Flat TE、主樑孔預留）。
"""
import csv
import io
import math
import os
import Rhino
import Rhino.Geometry as rg
import scriptcontext as sc


# ============================================================
# 1. 參數設定區（對齊 WindBlade 資料夾結構）
# ============================================================
PROJECT_ROOT = r"/Users/brainbrian2000/Documents/SideProj/WindBlade"
CSV_PATH = os.path.join(PROJECT_ROOT, "outputs", "blade_geometry.csv")
PROFILE_DIR = os.path.join(PROJECT_ROOT, "download_area", "airfoil_profile")

# 幾何與堆疊設定
STACKING_FRAC = 0.25          # 堆疊與旋轉基準點 (0.25 = 1/4 弦長，0.0 = 前緣)
RESAMPLE_POINTS = 64          # 翼形本體重取樣點數，確保 SG6040/SG6043 Loft 不扭曲
USE_ABS_PITCH = True          # True = 用 theta_p_abs_deg；False = 用 twist_rel_tip_deg
Z_START_AT_ZERO = True        # True = 將最內側葉根移到 Z=0，方便直接對齊 H2D 熱床

# 3D 列印後緣強化設定（針對 H2D 0.4 mm 噴頭）
MIN_TE_THICKNESS_MM = 0.6     # 最小平切後緣厚度 (mm)，建議 0.6 ~ 0.8；設 0 表示不加厚
TE_BLEND_START = 0.70         # 從弦長 70% 處才開始平滑撐開後緣，保留前段原始翼形與 100% 弦長
CREATE_LOFT = True            # True = 自動 Loft 並封閉實體
SPAR_HOLE_DIA_MM = 0.0        # 貫穿式碳纖管孔徑 (mm)，設 0 不挖孔（例如 6.0 或 8.0）


# ============================================================
# 2. 輔助函式：讀取 .dat、方向防呆、後段平滑撐開尾緣
# ============================================================
def find_airfoil_dat(airfoil_name):
    """在 download_area/airfoil_profile/ 自動比對檔名 (支援 sg6040-il.dat / SG6040.dat)"""
    target = airfoil_name.strip().lower()
    for fname in os.listdir(PROFILE_DIR):
        if not fname.lower().endswith((".dat", ".txt", ".csv")):
            continue
        stem = os.path.splitext(fname)[0].lower()
        if stem == target or target in stem:
            return os.path.join(PROFILE_DIR, fname)
    raise FileNotFoundError("在 {} 找不到翼形 {} 的座標檔".format(PROFILE_DIR, airfoil_name))


def load_dat_points(dat_path):
    """讀取 Selig 格式座標，正規化到 0~1，去除連續重複點並統一為 上後緣 -> 前緣 -> 下後緣"""
    pts = []
    with io.open(dat_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                x, y = float(parts[0]), float(parts[1])
                pts.append((x, y))
            except ValueError:
                continue  # 跳過第一行翼形名稱標題

    if len(pts) < 10:
        raise ValueError("座標點數過少: {}".format(dat_path))

    # 若 x 座標是 0~100 百分比，正規化到 0~1
    max_x = max(abs(p[0]) for p in pts)
    if max_x > 2.0:
        pts = [(p[0] / 100.0, p[1] / 100.0) for p in pts]

    # 去除連續重複點，避免 InterpolatedCurve 產生奇異點
    cleaned = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - cleaned[-1][0], p[1] - cleaned[-1][1]) > 1e-6:
            cleaned.append(p)
    pts = cleaned

    # 統一方向：前半段為上表面 (平均 y 較大)，後半段為下表面
    le_idx = min(range(len(pts)), key=lambda i: pts[i][0])
    if 0 < le_idx < len(pts) - 1:
        upper_y = sum(p[1] for p in pts[:le_idx]) / float(le_idx)
        lower_y = sum(p[1] for p in pts[le_idx + 1:]) / float(len(pts) - le_idx - 1)
        if upper_y < lower_y:
            pts.reverse()

    return pts


def apply_blunt_trailing_edge(pts, te_ratio, blend_start=0.70):
    """保留 100% 弦長，僅在 x >= blend_start 後段平滑撐開上下表面至目標厚度比例 te_ratio"""
    if te_ratio <= 0.0:
        return pts

    # 扣除原本 .dat 已有的尾緣開口，避免重複疊加過厚
    existing_te = abs(pts[0][1] - pts[-1][1])
    extra_te = max(0.0, te_ratio - existing_te)
    if extra_te <= 1e-6:
        return pts

    le_idx = min(range(len(pts)), key=lambda i: pts[i][0])
    denom = max(1.0 - blend_start, 1e-6)
    out = []

    for i, (x, y) in enumerate(pts):
        if x > blend_start:
            t = min(max((x - blend_start) / denom, 0.0), 1.0)
            # 二次過渡 (t^2)：在 blend_start 處斜率為 0 (C1 連續)，不產生表面折角
            shift = 0.5 * extra_te * (t * t)
        else:
            shift = 0.0

        if i < le_idx:
            out.append((x, y + shift))      # 上表面往上撐開
        elif i > le_idx:
            out.append((x, y - shift))      # 下表面往下撐開
        else:
            out.append((x, y))
    return out


def build_section_curve(airfoil_name, chord_mm, z_mm, angle_deg):
    """產生單一 Z 高度的封閉 3D 翼形曲線（翼形本體平滑 + 後緣真正平直封口）"""
    dat_path = find_airfoil_dat(airfoil_name)
    pts_2d = load_dat_points(dat_path)

    # 計算目標後緣厚度比例並套用後段平滑加厚
    te_ratio = (MIN_TE_THICKNESS_MM / chord_mm) if (MIN_TE_THICKNESS_MM > 0 and chord_mm > 0) else 0.0
    pts_2d = apply_blunt_trailing_edge(pts_2d, te_ratio, blend_start=TE_BLEND_START)

    # 轉換為 3D 點（平移堆疊點到原點 -> 縮放 -> 繞 Z 軸旋轉 -> 移至 Z 高度）
    rad = math.radians(angle_deg)
    cos_a, sin_a = math.cos(rad), math.sin(rad)

    rh_pts = []
    for x, y in pts_2d:
        lx = (x - STACKING_FRAC) * chord_mm
        ly = y * chord_mm
        rx = lx * cos_a - ly * sin_a
        ry = lx * sin_a + ly * cos_a
        rh_pts.append(rg.Point3d(rx, ry, z_mm))

    # 1) 先建構開放的翼形本體曲線（上後緣 -> 前緣 -> 下後緣）並統一重取樣
    body_crv = rg.Curve.CreateInterpolatedCurve(rh_pts, 3, rg.CurveKnotStyle.Chord)
    if body_crv is None:
        body_crv = rg.PolylineCurve(rh_pts)
    rebuilt_body = body_crv.Rebuild(RESAMPLE_POINTS, 3, True)
    if rebuilt_body is not None:
        body_crv = rebuilt_body

    # 2) 若後緣有厚度開口，用直線 LineCurve 封口組成 PolyCurve（保留銳利平切後緣，不收圓）
    tol = sc.doc.ModelAbsoluteTolerance
    if body_crv.PointAtStart.DistanceTo(body_crv.PointAtEnd) > tol:
        te_line = rg.LineCurve(body_crv.PointAtEnd, body_crv.PointAtStart)
        poly = rg.PolyCurve()
        poly.Append(body_crv)
        poly.Append(te_line)
        poly.MakeClosed(tol * 2.0)
        return poly

    body_crv.MakeClosed(tol * 2.0)
    return body_crv


# ============================================================
# 3. 主程式：讀取 CSV、繪製曲線、Loft 封閉實體
# ============================================================
def main():
    if not os.path.exists(CSV_PATH):
        print("找不到 CSV 檔案:", CSV_PATH)
        return

    sections = []
    with io.open(CSV_PATH, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            z_mm = float(row["r_m"]) * 1000.0
            chord_mm = float(row["chord_mm"])
            angle_deg = float(row["theta_p_abs_deg" if USE_ABS_PITCH else "twist_rel_tip_deg"])
            airfoil = row["airfoil"].strip()
            sections.append((z_mm, chord_mm, angle_deg, airfoil))

    if not sections:
        print("CSV 內沒有剖面資料！")
        return

    sections.sort(key=lambda s: s[0])
    z_offset = sections[0][0] if Z_START_AT_ZERO else 0.0

    curves = []
    for z_mm, chord_mm, angle_deg, airfoil in sections:
        crv = build_section_curve(airfoil, chord_mm, z_mm - z_offset, angle_deg)
        curves.append(crv)
        sc.doc.Objects.AddCurve(crv)

    print("已建立 {} 條 3D 剖面曲線（沿 Z 軸延伸，Flat TE={} mm）".format(
        len(curves), MIN_TE_THICKNESS_MM
    ))

    if CREATE_LOFT and len(curves) >= 2:
        lofts = rg.Brep.CreateFromLoft(
            curves,
            rg.Point3d.Unset,
            rg.Point3d.Unset,
            rg.LoftType.Normal,
            False,
        )
        if lofts:
            blade = lofts[0]
            capped = blade.CapPlanarHoles(sc.doc.ModelAbsoluteTolerance)
            target_brep = capped if capped is not None else blade

            # 選用：挖出貫穿式碳纖管主樑孔 (沿 Z 軸位於原點 X=0, Y=0)
            if SPAR_HOLE_DIA_MM > 0 and capped is not None:
                z_max = sections[-1][0] - z_offset
                cyl = rg.Cylinder(
                    rg.Circle(
                        rg.Plane(rg.Point3d(0, 0, -2.0), rg.Vector3d.ZAxis),
                        SPAR_HOLE_DIA_MM * 0.5,
                    ),
                    z_max + 4.0,
                ).ToBrep(True, True)
                diff = rg.Brep.CreateBooleanDifference(
                    [target_brep], [cyl], sc.doc.ModelAbsoluteTolerance
                )
                if diff:
                    target_brep = diff[0]
                    print("已挖除直徑 {:.1f} mm 的貫穿主樑孔".format(SPAR_HOLE_DIA_MM))

            sc.doc.Objects.AddBrep(target_brep)
            print("已生成 3D 葉片實體 (Closed={})".format(target_brep.IsSolid))
        else:
            print("Loft 失敗，請檢查各剖面曲線方向與封閉狀態。")

    sc.doc.Views.Redraw()


if __name__ == "__main__":
    main()