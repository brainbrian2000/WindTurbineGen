from __future__ import annotations
"""polar_io.py — 翼形極曲線匯入、多 Re 內插、Viterna 360° 外插與 Du-Selig 3D 修正"""
"""work with gemini"""

import re
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def parse_re_value(filename: str, header_lines: list[str]) -> float | None:
    """從檔頭或檔名自動解析 Reynolds number。"""
    for ln in header_lines:
        unquoted = ln.replace('"', "")
        # 1) XFOIL 原始格式: "Re =  0.100 e 6"
        m_xf = re.search(
            r"\bre\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*e\s*([+-]?\s*[0-9]+)",
            unquoted.replace(",", ""),
            flags=re.IGNORECASE,
        )
        if m_xf:
            return float(m_xf.group(1)) * (10.0 ** int(m_xf.group(2).replace(" ", "")))
        # 2) 千分位逗號格式: "Reynolds number,100,000"
        m_comma = re.search(
            r"(?:reynolds\s*(?:number)?|\bre)\s*[:=,\s]+\s*([0-9]{1,3}(?:,[0-9]{3})+)",
            unquoted,
            flags=re.IGNORECASE,
        )
        if m_comma:
            return float(m_comma.group(1).replace(",", ""))
        # 3) 一般數值/科學記號: "Reynolds number,100000" 或 "Re=5e4"
        m_hdr = re.search(
            r"(?:reynolds\s*(?:number)?|\bre)\s*[:=,\s]+\s*([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)",
            unquoted.replace(",", " "),
            flags=re.IGNORECASE,
        )
        if m_hdr:
            val = float(m_hdr.group(1))
            if val >= 1000:
                return val

    # 4) 檔名備援 (e.g. SG6043_Re3e4.csv, xf-sg6040-il-100000-n9.csv)
    stem = Path(filename).stem
    m_re = re.search(
        r"(?:^|[_-])re[_=]?([0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?)(?=$|[_-])",
        stem,
        flags=re.IGNORECASE,
    )
    if m_re:
        return float(m_re.group(1))
    m_at = re.search(r"[_-]([0-9]{4,8})(?:-n[0-9]+)?$", stem, flags=re.IGNORECASE)
    if m_at:
        return float(m_at.group(1))
    return None


def _viterna_branch(
    alpha_deg: np.ndarray,
    alpha_s_deg: float,
    cl_s: float,
    cd_s: float,
    cd_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Viterna-Corrigan (1982) 失速後分支 (alpha_s_deg < alpha_deg <= 90)。"""
    a_s = np.radians(np.clip(abs(alpha_s_deg), 1.0, 85.0))
    sin_s = np.sin(a_s)
    cos_s = np.cos(a_s)

    b1 = cd_max
    b2 = (cd_s - cd_max * sin_s**2) / cos_s
    a1 = b1 / 2.0
    a2 = (cl_s - cd_max * sin_s * cos_s) * sin_s / (cos_s**2)

    a = np.radians(np.clip(alpha_deg, 1e-3, 90.0))
    cl = a1 * np.sin(2.0 * a) + a2 * (np.cos(a) ** 2) / np.sin(a)
    cd = b1 * (np.sin(a) ** 2) + b2 * np.cos(a)
    return cl, np.maximum(cd, 1e-4)


def extrapolate_viterna_360(
    alpha_deg: np.ndarray,
    cl: np.ndarray,
    cd: np.ndarray,
    aspect_ratio: float = 10.0,
    step_deg: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """將有限攻角極曲線平滑外插至 [-180°, +180°]。"""
    order = np.argsort(alpha_deg)
    a_raw, cl_raw, cd_raw = alpha_deg[order], cl[order], np.maximum(cd[order], 1e-6)
    _, uniq = np.unique(a_raw, return_index=True)
    a_raw, cl_raw, cd_raw = a_raw[uniq], cl_raw[uniq], cd_raw[uniq]

    cd_max = max(1.11 + 0.018 * aspect_ratio, float(np.max(cd_raw)) * 1.05)
    a_pos, cl_pos, cd_pos = float(a_raw[-1]), float(cl_raw[-1]), float(cd_raw[-1])
    a_neg, cl_neg, cd_neg = float(a_raw[0]), float(cl_raw[0]), float(cd_raw[0])
    denom_pos = max(abs(a_pos), 1.0)
    denom_neg = max(abs(a_neg), 1.0)

    # 1) (a_pos, 90°]
    hi_1 = np.arange(a_pos + step_deg, 90.0, step_deg)
    hi_1 = np.append(hi_1, 90.0) if a_pos < 90.0 else np.array([])
    cl_hi1, cd_hi1 = (
        _viterna_branch(hi_1, a_pos, cl_pos, cd_pos, cd_max)
        if hi_1.size
        else (np.array([]), np.array([]))
    )

    # 2) (90°, 180°]: 對稱鏡射 (90° 處 CL=0、CD=CDmax 連續；180° 處 CL 平滑歸零)
    hi_2 = np.arange(90.0 + step_deg, 180.0, step_deg)
    hi_2 = np.append(hi_2, 180.0)
    adj_hi2 = np.clip(180.0 - hi_2, denom_pos, 90.0)
    cl_hi2_ref, cd_hi2_ref = _viterna_branch(adj_hi2, a_pos, cl_pos, cd_pos, cd_max)
    cl_hi2 = np.where(
        hi_2 < 180.0 - abs(a_pos),
        -0.7 * cl_hi2_ref,
        -0.7 * cl_pos * (180.0 - hi_2) / denom_pos,
    )
    cd_hi2 = np.maximum(np.where(hi_2 <= 180.0 - abs(a_pos), cd_hi2_ref, cd_pos), 1e-4)

    # 3) [-90°, a_neg): 以負失速端點做符號鏡射
    lo_1 = np.arange(-90.0, a_neg, step_deg)
    if lo_1.size == 0 or lo_1[0] > -90.0:
        lo_1 = np.insert(lo_1, 0, -90.0) if a_neg > -90.0 else np.array([])
    if lo_1.size:
        cl_lo1_mag, cd_lo1 = _viterna_branch(np.abs(lo_1), abs(a_neg), abs(cl_neg), cd_neg, cd_max)
        cl_lo1 = (-1.0 if cl_neg <= 0 else 1.0) * cl_lo1_mag
    else:
        cl_lo1, cd_lo1 = np.array([]), np.array([])

    # 4) [-180°, -90°)
    lo_2 = np.arange(-180.0, -90.0, step_deg)
    adj_lo2 = np.clip(180.0 + lo_2, denom_neg, 90.0)
    cl_lo2_ref, cd_lo2_ref = _viterna_branch(adj_lo2, abs(a_neg), abs(cl_neg), cd_neg, cd_max)
    cl_lo2 = np.where(
        lo_2 > -180.0 + abs(a_neg),
        0.7 * cl_lo2_ref,
        0.7 * abs(cl_neg) * (180.0 + lo_2) / denom_neg,
    )
    cd_lo2 = np.maximum(np.where(lo_2 > -180.0 + abs(a_neg), cd_lo2_ref, cd_neg), 1e-4)

    a_full = np.concatenate([lo_2, lo_1, a_raw, hi_1, hi_2])
    cl_full = np.concatenate([cl_lo2, cl_lo1, cl_raw, cl_hi1, cl_hi2])
    cd_full = np.concatenate([cd_lo2, cd_lo1, cd_raw, cd_hi1, cd_hi2])

    order_f = np.argsort(a_full)
    a_full, cl_full, cd_full = a_full[order_f], cl_full[order_f], cd_full[order_f]
    _, uniq_f = np.unique(np.round(a_full, 6), return_index=True)
    return a_full[uniq_f], cl_full[uniq_f], cd_full[uniq_f]


def apply_du_selig_3d(
    alpha_deg: float,
    cl_2d: float,
    cd_2d: float,
    r_over_R: float,
    c_over_r: float,
    tsr: float,
    alpha0_deg: float = -2.0,
    cl_slope_per_rad: float = 2.0 * np.pi,
    correct_drag: bool = False,
) -> tuple[float, float]:
    """Du-Selig (1998) 3D 旋轉失速延遲修正 (主要影響葉根 r/R < 0.4 之高攻角區)。"""
    if r_over_R <= 1e-4 or c_over_r <= 0.0 or tsr <= 0.0:
        return cl_2d, cd_2d
    if alpha_deg <= alpha0_deg or alpha_deg >= 50.0:
        return cl_2d, cd_2d

    lam_ds = tsr / np.sqrt(1.0 + tsr**2)
    a_c, b_c, d_c = 1.0, 1.0, 1.0
    expon = np.clip(d_c / (lam_ds * max(r_over_R, 1e-3)), 0.0, 20.0)
    cr = np.clip(c_over_r, 1e-4, 2.0)
    cr_pow = cr ** expon

    f_l = (1.0 / cl_slope_per_rad) * (
        (1.6 * cr / 0.1267) * (a_c - cr_pow) / (b_c + cr_pow) - 1.0
    )
    f_l = float(np.clip(f_l, 0.0, 1.0))

    # 30°~50° 平滑遞減至 0，避免過度拉高深失速升力
    if alpha_deg > 30.0:
        f_l *= 0.5 * (1.0 + np.cos(np.pi * (alpha_deg - 30.0) / 20.0))

    cl_pot = cl_slope_per_rad * np.radians(alpha_deg - alpha0_deg)
    cl_3d = cl_2d + f_l * (cl_pot - cl_2d)

    cd_3d = cd_2d
    if correct_drag:
        cd_3d = max(cd_2d - f_l * (cd_2d - 0.015), 1e-4)
    return float(cl_3d), float(cd_3d)


class MultiRePolarTable:
    """管理單一翼形在多組 Re 下的極曲線 (log10-Re 內插 + Viterna 360° 外插)。"""

    def __init__(
        self,
        name: str,
        curves: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
        use_viterna: bool = True,
        aspect_ratio: float = 10.0,
    ):
        if not curves:
            raise ValueError(f"翼形 {name} 的極曲線清單不可為空")
        self.name = name
        self.use_viterna = use_viterna
        self.aspect_ratio = aspect_ratio
        self.raw_curves = sorted(curves, key=lambda x: x[0])
        self.re_values = np.array([c[0] for c in self.raw_curves], dtype=float)
        self.log_re = np.log10(self.re_values)

        self.curves: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]] = []
        self.alpha0_values: list[float] = []
        self.slope_values: list[float] = []
        for re_v, a, cl, cd in self.raw_curves:
            cl_order = np.argsort(cl)
            alpha0 = (
                float(np.interp(0.0, cl[cl_order], a[cl_order]))
                if (cl.min() <= 0.0 <= cl.max())
                else -2.0
            )
            lin_mask = (a >= -2.0) & (a <= 6.0)
            if np.sum(lin_mask) >= 3:
                slope_rad = float(np.degrees(np.polyfit(a[lin_mask], cl[lin_mask], 1)[0]))
                slope_rad = float(np.clip(slope_rad, 3.0, 2.0 * np.pi))
            else:
                slope_rad = 2.0 * np.pi
            self.alpha0_values.append(alpha0)
            self.slope_values.append(slope_rad)

            if use_viterna:
                a_e, cl_e, cd_e = extrapolate_viterna_360(a, cl, cd, aspect_ratio=aspect_ratio)
                self.curves.append((re_v, a_e, cl_e, cd_e))
            else:
                self.curves.append((re_v, a, cl, cd))

    @staticmethod
    def _eval_single(curve, alpha_deg: float) -> tuple[float, float]:
        _, a, cl, cd = curve
        return float(np.interp(alpha_deg, a, cl)), float(np.interp(alpha_deg, a, cd))

    def get_linear_meta(self, re_val: float) -> tuple[float, float]:
        """取得最接近 Re 之零升力角 alpha0 與線性升力斜率 (rad^-1)。"""
        log_r = np.log10(max(float(re_val), 1.0))
        idx = int(np.argmin(np.abs(self.log_re - log_r)))
        return self.alpha0_values[idx], self.slope_values[idx]

    def eval(self, alpha_deg: float, re_val: float) -> tuple[float, float]:
        """依 (alpha_deg, Re) 內插回傳 (CL, CD)；超出 Re 範圍夾取端點。"""
        log_r = np.log10(max(float(re_val), 1.0))
        if log_r <= self.log_re[0]:
            return self._eval_single(self.curves[0], alpha_deg)
        if log_r >= self.log_re[-1]:
            return self._eval_single(self.curves[-1], alpha_deg)

        hi = int(np.searchsorted(self.log_re, log_r, side="right"))
        lo = hi - 1
        w = (log_r - self.log_re[lo]) / (self.log_re[hi] - self.log_re[lo])
        cl_lo, cd_lo = self._eval_single(self.curves[lo], alpha_deg)
        cl_hi, cd_hi = self._eval_single(self.curves[hi], alpha_deg)
        return (1.0 - w) * cl_lo + w * cl_hi, max((1.0 - w) * cd_lo + w * cd_hi, 1e-6)

    def best_ld_point(self, re_val: float) -> tuple[float, float, float, float]:
        """從原始附著流數據範圍取得指定 Re 的最大 L/D 點: (alpha_opt, cl_opt, cd_opt, ld_max)。"""
        log_r = np.log10(max(float(re_val), 1.0))
        idx = int(np.argmin(np.abs(self.log_re - log_r)))
        a_ref = self.raw_curves[idx][1]
        cl_list, cd_list = zip(*(self.eval(float(a), re_val) for a in a_ref))
        cl_arr, cd_arr = np.array(cl_list), np.maximum(np.array(cd_list), 1e-6)
        ld = cl_arr / cd_arr
        best_i = int(np.argmax(ld))
        return float(a_ref[best_i]), float(cl_arr[best_i]), float(cd_arr[best_i]), float(ld[best_i])


    def select_cl_band_point(
        self,
        Re: float,
        margin_ratio: float = 0.10,      # 距離 Cl_max 往下退 10% -> 中心在 0.90 * Cl_max
        band_half_width: float = 0.05,   # 上下容許 ±5% -> 區間 [0.85, 0.95] * Cl_max
        alpha_min: float = -2.0,
        alpha_max: float = 18.0,
    ) -> tuple[float, float, float]:
        """在失速前 [1 - margin - band, 1 - margin + band] * Cl_max 區間內，
        挑選 L/D 最高的 (alpha_opt, cl_opt, cd_opt)。
        """
        alphas = np.linspace(alpha_min, alpha_max, 201)  # 0.1° 解析度
        cl_arr = np.empty_like(alphas)
        cd_arr = np.empty_like(alphas)
        for i, a in enumerate(alphas):
            cl_arr[i], cd_arr[i] = self.eval(float(a), float(Re))

        # 1) 找失速峰值 (Cl_max, alpha_stall)
        idx_stall = int(np.argmax(cl_arr))
        cl_max = float(cl_arr[idx_stall])

        # 2) 只保留失速前的線性/上升段，避免抓到失速後掉落的那一側
        a_pre = alphas[: idx_stall + 1]
        cl_pre = cl_arr[: idx_stall + 1]
        cd_pre = cd_arr[: idx_stall + 1]

        # 3) 計算比例區間，例如 10% ± 5% -> [0.85 * Cl_max, 0.95 * Cl_max]
        cl_low = cl_max * max(0.0, 1.0 - margin_ratio - band_half_width)
        cl_high = cl_max * min(1.0, 1.0 - margin_ratio + band_half_width)

        mask = (a_pre >= 0.0) & (cl_pre >= cl_low) & (cl_pre <= cl_high) & (cd_pre > 1e-5)

        if np.any(mask):
            ld = np.full_like(cl_pre, -1.0)
            ld[mask] = cl_pre[mask] / cd_pre[mask]
            idx = int(np.argmax(ld))
        else:
            # 保底：選最接近區間中心 (1 - margin_ratio) * Cl_max 的失速前點
            cl_target = cl_max * (1.0 - margin_ratio)
            idx = int(np.argmin(np.abs(cl_pre - cl_target)))

        return float(a_pre[idx]), float(cl_pre[idx]), float(cd_pre[idx])


def _load_polar_file(path: Path, header_skip: int = 0) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """讀取單一 CSV 或 XFOIL TXT 極曲線檔。"""
    raw_lines = path.read_text(encoding="utf-8-sig").splitlines()
    re_val = parse_re_value(path.name, raw_lines[:20])
    if re_val is None:
        raise ValueError(f"無法從檔名或檔頭辨識 Reynolds number: {path.name}")

    start_row = header_skip
    if start_row == 0:
        for idx, ln in enumerate(raw_lines[:25]):
            low = ln.lower()
            if "alpha" in low and "cl" in low and "cd" in low:
                start_row = idx + 2 if (idx + 1 < len(raw_lines) and "---" in raw_lines[idx + 1]) else idx + 1
                break

    rows = []
    for ln in raw_lines[start_row:]:
        s = ln.strip()
        if not s:
            continue
        parts = s.split(",") if "," in s else s.split()
        if len(parts) < 3:
            continue
        try:
            a_v, cl_v, cd_v = float(parts[0]), float(parts[1]), float(parts[2])
        except ValueError:
            continue
        if np.isfinite(a_v) and np.isfinite(cl_v) and np.isfinite(cd_v):
            rows.append((a_v, cl_v, max(cd_v, 1e-6)))

    if not rows:
        raise ValueError(f"檔案中沒有有效 (alpha, CL, CD) 數值: {path.name}")

    arr = np.array(rows, dtype=float)
    arr = arr[np.argsort(arr[:, 0])]
    _, uniq_idx = np.unique(arr[:, 0], return_index=True)
    arr = arr[uniq_idx]
    return re_val, arr[:, 0], arr[:, 1], arr[:, 2]

'''
def load_polar_folder(
    folder: Path,
    use_viterna: bool = True,
    aspect_ratio: float = 10.0,
) -> MultiRePolarTable:
    """讀取單一翼形資料夾內所有 .csv/.txt/.pol 極曲線檔案。"""
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".txt", ".pol"}
    )
    if not files:
        raise FileNotFoundError(f"資料夾內找不到極曲線檔案: {folder}")
    curves = [_load_polar_file(p) for p in files]
    return MultiRePolarTable(folder.name, curves, use_viterna=use_viterna, aspect_ratio=aspect_ratio)


def load_airfoil_library(
    coeff_dir: Path,
    n_sections: int,
    order_csv: Path | None = None,
    use_viterna: bool = True,
    aspect_ratio: float = 10.0,
) -> list[MultiRePolarTable]:
    """載入翼形庫，支援子資料夾（多 Re）或扁平資料夾（配合 order_csv 自動配對名稱）。"""
    coeff_dir = Path(coeff_dir)
    if not coeff_dir.exists():
        raise FileNotFoundError(f"找不到翼形極曲線資料夾: {coeff_dir}")

    subdirs = sorted(p for p in coeff_dir.iterdir() if p.is_dir())
    lib_dict: dict[str, MultiRePolarTable] = {}

    if subdirs:
        for sd in subdirs:
            lib_dict[sd.name.lower()] = load_polar_folder(sd, use_viterna=use_viterna, aspect_ratio=aspect_ratio)
    else:
        for p in sorted(coeff_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in {".csv", ".txt", ".pol"}:
                curve = _load_polar_file(p)
                lib_dict[p.stem.lower()] = MultiRePolarTable(
                    p.stem, [curve], use_viterna=use_viterna, aspect_ratio=aspect_ratio
                )

    if order_csv is not None and Path(order_csv).exists():
        raw = np.loadtxt(order_csv, dtype=str, delimiter=",", ndmin=2)
        ordered_names = [str(row[0]).strip() for row in raw]
        tables: list[MultiRePolarTable] = []
        for nm in ordered_names:
            key = nm.lower()
            matched = lib_dict.get(key)
            if matched is None:
                hits = [v for k, v in lib_dict.items() if key in k]
                if not hits:
                    raise KeyError(f"order_csv 中的翼形 '{nm}' 在 {coeff_dir} 找不到對應資料")
                matched = hits[0]
            tables.append(matched)
    else:
        tables = list(lib_dict.values())

    if len(tables) == 1 and n_sections > 1:
        tables = tables * n_sections
    elif len(tables) != n_sections:
        raise ValueError(
            f"翼形數量 ({len(tables)}) 與 n_sections ({n_sections}) 不一致；"
            f"請提供 1 組 (全葉片共用) 或剛好 {n_sections} 組翼形。"
        )
    return tables
'''
def load_polar_folder(
    folder: Path,
    use_viterna: bool = True,
    aspect_ratio: float = 10.0,
    filename_filter: str | None = None,
) -> MultiRePolarTable:
    """讀取單一翼形資料夾內所有 .csv/.txt/.pol 極曲線檔案，可依關鍵字過濾檔名。"""
    files = sorted(
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".csv", ".txt", ".pol"}
        and (filename_filter is None or filename_filter.lower() in p.name.lower())
    )
    if not files:
        raise FileNotFoundError(
            f"資料夾內找不到符合條件的極曲線檔案: {folder} (filter={filename_filter})"
        )
    curves = [_load_polar_file(p) for p in files]
    return MultiRePolarTable(folder.name, curves, use_viterna=use_viterna, aspect_ratio=aspect_ratio)


def load_airfoil_library(
    coeff_dir: Path,
    n_sections: int,
    order_csv: Path | None = None,
    use_viterna: bool = True,
    aspect_ratio: float = 10.0,
    filename_filter: str | None = None,
) -> list[MultiRePolarTable]:
    """載入翼形庫，支援子資料夾（多 Re）或扁平資料夾（配合 order_csv 自動配對名稱）。"""
    coeff_dir = Path(coeff_dir)
    if not coeff_dir.exists():
        raise FileNotFoundError(f"找不到翼形極曲線資料夾: {coeff_dir}")

    subdirs = sorted(p for p in coeff_dir.iterdir() if p.is_dir())
    lib_dict: dict[str, MultiRePolarTable] = {}

    if subdirs:
        for sd in subdirs:
            lib_dict[sd.name.lower()] = load_polar_folder(
                sd,
                use_viterna=use_viterna,
                aspect_ratio=aspect_ratio,
                filename_filter=filename_filter,
            )
    else:
        for p in sorted(coeff_dir.iterdir()):
            if (
                p.is_file()
                and p.suffix.lower() in {".csv", ".txt", ".pol"}
                and (filename_filter is None or filename_filter.lower() in p.name.lower())
            ):
                curve = _load_polar_file(p)
                lib_dict[p.stem.lower()] = MultiRePolarTable(
                    p.stem, [curve], use_viterna=use_viterna, aspect_ratio=aspect_ratio
                )

    if order_csv is not None and Path(order_csv).exists():
        raw = np.loadtxt(order_csv, dtype=str, delimiter=",", ndmin=2)
        ordered_names = [str(row[0]).strip() for row in raw]
        tables: list[MultiRePolarTable] = []
        for nm in ordered_names:
            key = nm.lower()
            matched = lib_dict.get(key)
            if matched is None:
                hits = [v for k, v in lib_dict.items() if key in k]
                if not hits:
                    raise KeyError(f"order_csv 中的翼形 '{nm}' 在 {coeff_dir} 找不到對應資料")
                matched = hits[0]
            tables.append(matched)
    else:
        tables = list(lib_dict.values())

    if len(tables) == 1 and n_sections > 1:
        tables = tables * n_sections
    elif len(tables) != n_sections:
        raise ValueError(
            f"翼形數量 ({len(tables)}) 與 n_sections ({n_sections}) 不一致；"
            f"請提供 1 組 (全葉片共用) 或剛好 {n_sections} 組翼形。"
        )
    return tables
def make_polar_evaluator(
    tables: list[MultiRePolarTable],
    use_du_selig: bool = False,
    correct_drag_3d: bool = False,
):
    """建立回呼函式 polar_fn(alpha_deg_arr, re_arr, r_over_R, c_over_r, tsr) -> (cl, cd)。"""
    def polar_fn(
        alpha_arr: np.ndarray,
        re_arr: np.ndarray,
        r_over_R: np.ndarray,
        c_over_r: np.ndarray,
        tsr: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        cl_out = np.empty_like(alpha_arr, dtype=float)
        cd_out = np.empty_like(alpha_arr, dtype=float)
        for i, tbl in enumerate(tables):
            cl_i, cd_i = tbl.eval(float(alpha_arr[i]), float(re_arr[i]))
            if use_du_selig:
                a0, slp = tbl.get_linear_meta(float(re_arr[i]))
                cl_i, cd_i = apply_du_selig_3d(
                    float(alpha_arr[i]), cl_i, cd_i,
                    float(r_over_R[i]), float(c_over_r[i]), float(tsr),
                    alpha0_deg=a0, cl_slope_per_rad=slp, correct_drag=correct_drag_3d,
                )
            cl_out[i] = cl_i
            cd_out[i] = cd_i
        return cl_out, cd_out

    return polar_fn


def plot_airfoil_profiles(profile_dir: Path, output_dir: Path, skiprows: int = 10) -> None:
    """安全繪製翼形幾何剖面圖。"""
    profile_dir, output_dir = Path(profile_dir), Path(output_dir)
    if not profile_dir.exists():
        print(f"[跳過] 找不到翼形座標資料夾: {profile_dir}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(profile_dir.glob("*.csv")):
        data = np.loadtxt(p, skiprows=skiprows, delimiter=",")
        fig, ax = plt.subplots(figsize=(6, 2.2), constrained_layout=True)
        ax.plot(data[:, 0], data[:, 1], linewidth=1.5)
        ax.set_xlim(-1, 101)
        ax.set_ylim(-20.2, 20.2)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(f"Airfoil Profile: {p.stem}")
        ax.grid()
        fig.savefig(output_dir / f"{p.stem}_plot.png", dpi=200)
        plt.close(fig)


def make_demo_polar_library(
    n_sections: int,
    use_viterna: bool = True,
    aspect_ratio: float = 10.0,
) -> list[MultiRePolarTable]:
    """內建合成低 Re 翼形極曲線 (近似 SG6043)，供無 CSV 時測試整條流程。"""
    alphas = np.arange(-8.0, 17.0, 1.0)
    curves = []
    for re_v, slope_fac, stall_a, cd0 in [
        (30_000.0, 0.88, 10.5, 0.036),
        (50_000.0, 0.94, 11.5, 0.026),
        (100_000.0, 1.00, 12.5, 0.018),
    ]:
        cl = np.where(
            alphas <= stall_a,
            0.35 + slope_fac * 0.095 * alphas,
            0.35 + slope_fac * 0.095 * stall_a - 0.06 * (alphas - stall_a),
        )
        cd = cd0 + 0.00045 * (alphas - 4.0) ** 2 + np.where(alphas > stall_a, 0.028 * (alphas - stall_a), 0.0)
        curves.append((re_v, alphas.copy(), cl, np.maximum(cd, 1e-4)))

    base_table = MultiRePolarTable("DEMO_SG6043", curves, use_viterna=use_viterna, aspect_ratio=aspect_ratio)
    return [base_table] * n_sections