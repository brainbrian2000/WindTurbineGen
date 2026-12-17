# -*- coding: utf-8 -*-
"""
Rhino 8 Python 腳本：讀取 outputs/blade_geometry.csv 與翼形座標檔 (.dat)，
沿 Z 軸生成 3D 剖面曲線並 Loft 成封閉實體（支援鈍尾緣加厚與主樑孔預留）。
"""
import csv
import math
import os
import Rhino
import Rhino.Geometry as rg
import scriptcontext as sc
import io


# ============================================================
# 1. 參數設定區（直接對齊你的 WindBlade 資料夾結構）
# ============================================================
PROJECT_ROOT = r"/Users/brainbrian2000/Documents/SideProj/WindBlade"
CSV_PATH = os.path.join(PROJECT_ROOT, "outputs", "blade_geometry.csv")
PROFILE_DIR = os.path.join(PROJECT_ROOT, "download_area", "airfoil_profile")

# 幾何與堆疊設定
STACKING_FRAC = 0.25          # 堆疊與旋轉基準點 (0.25 = 1/4 弦長，0.0 = 前緣)
RESAMPLE_POINTS = 64          # 統一重取樣點數，避免 SG6040/SG6043 過渡扭曲
USE_ABS_PITCH = True          # True = 用 theta_p_abs_deg；False = 用 twist_rel_tip_deg
Z_START_AT_ZERO = True        # True = 將最內側葉根移到 Z=0，方便直接對齊 H2D 熱床

# 3D 列印強化設定（針對 H2D 0.4 mm 噴頭與垂直列印）
MIN_TE_THICKNESS_MM = 0.8     # 最小尾緣厚度 (mm)，設 0 表示不加厚
CREATE_LOFT = True            # True = 自動 Loft 並封閉實體
SPAR_HOLE_DIA_MM = 0.0        # 貫穿式碳纖管孔徑 (mm)，設 0 不挖孔（例如 6.0 或 8.0）


# ============================================================
# 2. 輔助函式：讀取 .dat、重取樣、加厚尾緣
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
    """讀取 Selig 格式座標，回傳正規化 (x, y) tuple 清單"""
    pts = []
    # with open(dat_path, "r", encoding="utf-8-sig") as f:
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
    return pts


def apply_blunt_trailing_edge(pts, te_ratio):
    """將尾緣上下表面平滑張開至指定弦長比例 te_ratio，並封閉曲線"""
    if te_ratio <= 0.0:
        return pts
    # 找出前緣 (x 最小處) 分隔上下表面
    le_idx = min(range(len(pts)), key=lambda i: pts[i][0])
    out = []
    for i, (x, y) in enumerate(pts):
        shift = 0.5 * te_ratio * max(x, 0.0)
        if i < le_idx:
            # Selig 前半段通常為上表面 (y 向上)
            out.append((x, y + shift))
        elif i > le_idx:
            # 下表面 (y 向下)
            out.append((x, y - shift))
        else:
            out.append((x, y))
    return out


def build_section_curve(airfoil_name, chord_mm, z_mm, angle_deg):
    """產生單一 Z 高度的封閉 3D 翼形曲線"""
    dat_path = find_airfoil_dat(airfoil_name)
    pts_2d = load_dat_points(dat_path)

    # 計算加厚比例並套用鈍尾緣
    te_ratio = (MIN_TE_THICKNESS_MM / chord_mm) if (MIN_TE_THICKNESS_MM > 0 and chord_mm > 0) else 0.0
    pts_2d = apply_blunt_trailing_edge(pts_2d, te_ratio)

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

    # 使用 InterpolatedCurve 穿過原始座標點，並強制封閉成 Closed Curve
    if rh_pts[0].DistanceTo(rh_pts[-1]) > 1e-4:
        rh_pts.append(rh_pts[0])
    crv = rg.Curve.CreateInterpolatedCurve(rh_pts, 3, rg.CurveKnotStyle.Chord)
    if crv is None or not crv.IsClosed:
        crv = rg.PolylineCurve(rh_pts)

    # 統一重取樣點數，確保不同翼形之間 Loft 不會扭曲
    rebuilt = crv.Rebuild(RESAMPLE_POINTS, 3, True)
    return rebuilt if rebuilt is not None else crv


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

    print("已建立 {} 條 3D 剖面曲線（沿 Z 軸延伸）".format(len(curves)))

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
                    rg.Circle(rg.Plane(rg.Point3d(0, 0, -2.0), rg.Vector3d.ZAxis), SPAR_HOLE_DIA_MM * 0.5),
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