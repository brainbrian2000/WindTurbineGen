from __future__ import annotations
"""bem_core.py — 參數配置、元素中點網格、葉片設計與耦合 Re 的 BEM 求解器"""
"""work with gemini"""
import math
from dataclasses import dataclass
import numpy as np

# TRAPZ = getattr(np, "trapezoid", np.trapz)
TRAPZ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz


@dataclass
class RotorConfig:
    """集中管理所有風機設計與模擬參數。"""
    # --- 幾何與離散化 ---
    radius: float = 0.30              # 葉輪半徑 R (m)
    r_hub_ratio: float = 0.15         # 葉根比例 r_hub / R
    r_tip_ratio: float = 1.00         # 計算外緣比例 (元素中點會自動內縮，不會踩到 R)
    n_sections: int = 8               # 徑向元素數量
    n_blades: int = 3                 # 葉片數 B

    # --- 設計工況與流體參數 ---
    wind_speed: float = 5.0           # 設計風速 U_inf (m/s)
    rpm: float = 650.0                # 設計轉速 (RPM)
    rho: float = 1.112                # 空氣密度 (kg/m^3)
    mu: float = 1.81e-5               # 空氣動力黏滯係數 (Pa·s)
    target_power: float = 8.0         # 目標輸出功率 (W) (mode='target_cp' 時使用)

    # --- 物理修正開關 ---
    design_mode: str = "glauert"      # 'glauert' (最佳效率) 或 'target_cp' (鎖定目標功率)
    use_tip_loss: bool = True         # Prandtl 葉尖損失
    use_hub_loss: bool = True         # Prandtl 葉根損失
    use_viterna: bool = True          # Viterna-Corrigan 360° 失速後外插
    viterna_aspect_ratio: float = 10.0
    use_du_selig: bool = True         # Du-Selig 3D 葉根旋轉失速延遲修正 (升力)
    use_du_selig_drag: bool = False   # 預設關閉阻力折減，維持保守預估

    # --- 製造與結構限制 ---
    max_solidity: float = 0.85        # 最大局部實度 B*c/(2*pi*r)
    min_chord: float = 0.015          # 最小可製造弦長 (m)
    max_chord: float = 0.120          # 最大可製造弦長 (m)

    # --- 求解器設定 ---
    max_iter: int = 200
    tol: float = 1e-5
    relax: float = 0.30
    re_relax: float = 0.50


def radial_grid(cfg: RotorConfig) -> tuple[np.ndarray, np.ndarray]:
    """產生葉片元素中點 (cell-center) 與各段寬度 dr，避開葉根/葉尖 F->0 奇異點。"""
    r_hub = cfg.r_hub_ratio * cfg.radius
    r_outer = cfg.r_tip_ratio * cfg.radius
    edges = np.linspace(r_hub, r_outer, cfg.n_sections + 1)
    r_mid = 0.5 * (edges[:-1] + edges[1:])
    dr = np.diff(edges)
    return r_mid, dr


def prandtl_loss(
    phi: np.ndarray,
    r: np.ndarray,
    R: float,
    r_hub: float,
    B: int,
    use_tip: bool = True,
    use_hub: bool = True,
) -> np.ndarray:
    """Prandtl 葉尖與葉根損失因子 F（正確使用 B/2）。"""
    sin_phi = np.maximum(np.abs(np.sin(phi)), 1e-6)
    F = np.ones_like(r, dtype=float)
    if use_tip:
        f_tip = (B / 2.0) * (R - r) / (r * sin_phi)
        F *= (2.0 / np.pi) * np.arccos(np.clip(np.exp(-np.clip(f_tip, 0.0, 50.0)), -1.0, 1.0))
    if use_hub:
        f_hub = (B / 2.0) * (r - r_hub) / (r_hub * sin_phi)
        F *= (2.0 / np.pi) * np.arccos(np.clip(np.exp(-np.clip(f_hub, 0.0, 50.0)), -1.0, 1.0))
    return np.maximum(F, 1e-4)


def design_blade(
    cfg: RotorConfig,
    alpha_opt_deg: np.ndarray,
    cl_opt: np.ndarray,
    mode: str | None = None,
) -> dict:
    """依設計條件產生葉片幾何 (chord, theta_p, twist, pitch_tip, solidity, Re_init)。"""
    design_mode = mode or cfg.design_mode
    omega = cfg.rpm * 2.0 * np.pi / 60.0
    lam = omega * cfg.radius / cfg.wind_speed
    r, dr = radial_grid(cfg)
    lam_r = r * lam / cfg.radius

    if design_mode == "glauert":
        phi = (2.0 / 3.0) * np.arctan(1.0 / lam_r)
        chord = (8.0 * np.pi * r / (cfg.n_blades * cl_opt)) * (1.0 - np.cos(phi))
    elif design_mode == "target_cp":
        p_avail = 0.5 * cfg.rho * np.pi * cfg.radius**2 * cfg.wind_speed**3
        cp_req = cfg.target_power / p_avail
        if cp_req > 16.0 / 27.0:
            raise ValueError(f"目標 Cp={cp_req:.3f} 超過 Betz 極限 (0.593)")
        a_grid = np.linspace(0.0, 1.0 / 3.0, 10001)
        a = float(a_grid[int(np.argmin(np.abs(4.0 * a_grid * (1.0 - a_grid) ** 2 - cp_req)))])
        ap = 0.5 * (-1.0 + np.sqrt(1.0 + 4.0 * a * (1.0 - a) / lam_r**2))
        phi = np.arctan((1.0 - a) / ((1.0 + ap) * lam_r))
        chord = (
            (8.0 * np.pi * r / (cfg.n_blades * cl_opt))
            * (a / (1.0 - a))
            * (np.sin(phi) ** 2 / np.cos(phi))
        )
    else:
        raise ValueError("design_mode 僅支援 'glauert' 或 'target_cp'")

    # chord = np.clip(chord, cfg.min_chord, cfg.max_chord)
    chord = enforce_smooth_decreasing_chord(r, chord, cfg.min_chord, cfg.max_chord, mode="monotone_smooth")
    theta_p = np.degrees(phi) - alpha_opt_deg
    pitch_tip = float(np.min(theta_p))
    twist = theta_p - pitch_tip

    solidity = cfg.n_blades * chord / (2.0 * np.pi * r)
    W_init = np.sqrt(cfg.wind_speed**2 + (omega * r) ** 2)
    Re_init = cfg.rho * W_init * chord / cfg.mu

    return {
        "r": r,
        "dr": dr,
        "lam_design": float(lam),
        "phi_design_deg": np.degrees(phi),
        "chord": chord,
        "theta_p": theta_p,
        "pitch_tip": pitch_tip,
        "twist": twist,
        "solidity": solidity,
        "Re_init": Re_init,
    }


def design_blade_with_re_loop(
    cfg: RotorConfig,
    tables: list,
    n_re_iters: int = 3,
    mode: str | None = None,
) -> dict:
    """以多 Re 極曲線做外層迭代，讓設計點自動對齊各剖面真實雷諾數。"""
    omega = cfg.rpm * 2.0 * np.pi / 60.0
    r, _ = radial_grid(cfg)
    re_est = cfg.rho * np.sqrt(cfg.wind_speed**2 + (omega * r) ** 2) * 0.05 / cfg.mu

    design = {}
    for _ in range(n_re_iters):
        alpha_opt = np.empty(cfg.n_sections, dtype=float)
        cl_opt = np.empty(cfg.n_sections, dtype=float)
        for i, tbl in enumerate(tables):
            # a_o, cl_o, _, _ = tbl.best_ld_point(float(re_est[i]))
            a_o, cl_o, cd_opt = tbl.select_cl_band_point(
                re_est[i],
                margin_ratio=0.10,
                band_half_width=0.05,
            )
            alpha_opt[i] = a_o
            cl_opt[i] = max(cl_o, 0.1)
        design = design_blade(cfg, alpha_opt, cl_opt, mode=mode)
        re_est = 0.5 * re_est + 0.5 * design["Re_init"]
    return design


def solve_bem(
    cfg: RotorConfig,
    r: np.ndarray,
    chord: np.ndarray,
    theta_p_deg: np.ndarray,
    lam: float,
    polar_fn,
    dr: np.ndarray | None = None,
    wind_speed: float | None = None,
) -> dict:
    """耦合局部 Re 的穩態 BEM 迭代求解器 (含 Prandtl 損失與 Spera 高推力修正)。"""
    B = cfg.n_blades
    R = cfg.radius
    r_hub = cfg.r_hub_ratio * R
    U = float(cfg.wind_speed if wind_speed is None else wind_speed)
    omega = lam * U / R
    sigma = B * chord / (2.0 * np.pi * r)
    r_over_R = r / R
    c_over_r = chord / r
    r_eff = np.clip(r, r_hub * 1.001, R * 0.999)
    lam_r = omega * r / U

    a = np.full_like(r, 0.2, dtype=float)
    ap = np.zeros_like(r, dtype=float)
    re_local = cfg.rho * np.sqrt(U**2 + (omega * r) ** 2) * chord / cfg.mu
    ac = 0.2
    converged = False
    iters = 0

    for it in range(1, cfg.max_iter + 1):
        iters = it
        phi = np.clip(np.arctan2(1.0 - a, (1.0 + ap) * lam_r), 1e-4, np.pi / 2.0 - 1e-4)
        W = np.sqrt((U * (1.0 - a)) ** 2 + (omega * r * (1.0 + ap)) ** 2)
        re_new = cfg.rho * W * chord / cfg.mu
        re_local = (1.0 - cfg.re_relax) * re_local + cfg.re_relax * re_new

        alpha_deg = np.degrees(phi) - theta_p_deg
        cl, cd = polar_fn(alpha_deg, re_local, r_over_R, c_over_r, lam)

        Cn = cl * np.cos(phi) + cd * np.sin(phi)
        Ct = cl * np.sin(phi) - cd * np.cos(phi)
        F = prandtl_loss(phi, r_eff, R, r_hub, B, cfg.use_tip_loss, cfg.use_hub_loss)

        K = 4.0 * F * np.sin(phi) ** 2 / np.maximum(sigma * np.maximum(Cn, 1e-6), 1e-9)
        a_std = 1.0 / (K + 1.0)
        disc = (K * (1.0 - 2.0 * ac) + 2.0) ** 2 + 4.0 * (K * ac**2 - 1.0)
        a_high = 0.5 * (2.0 + K * (1.0 - 2.0 * ac) - np.sqrt(np.maximum(disc, 0.0)))
        a_new = np.clip(np.where(a_std <= ac, a_std, a_high), -0.5, 0.95)

        denom = 4.0 * F * np.sin(phi) * np.cos(phi) - sigma * Ct
        ap_new = np.clip(np.where(np.abs(denom) > 1e-6, (sigma * Ct) / denom, 0.0), -0.5, 2.0)

        err = max(float(np.max(np.abs(a_new - a))), float(np.max(np.abs(ap_new - ap))))
        a = (1.0 - cfg.relax) * a + cfg.relax * a_new
        ap = (1.0 - cfg.relax) * ap + cfg.relax * ap_new
        if err < cfg.tol:
            converged = True
            break

    phi = np.clip(np.arctan2(1.0 - a, (1.0 + ap) * lam_r), 1e-4, np.pi / 2.0 - 1e-4)
    W2 = (U * (1.0 - a)) ** 2 + (omega * r * (1.0 + ap)) ** 2
    re_final = cfg.rho * np.sqrt(W2) * chord / cfg.mu
    alpha_deg = np.degrees(phi) - theta_p_deg
    cl, cd = polar_fn(alpha_deg, re_final, r_over_R, c_over_r, lam)
    Cn = cl * np.cos(phi) + cd * np.sin(phi)
    Ct = cl * np.sin(phi) - cd * np.cos(phi)

    dQ_dr = 0.5 * cfg.rho * W2 * B * chord * Ct * r
    dT_dr = 0.5 * cfg.rho * W2 * B * chord * Cn
    if dr is not None:
        torque = float(np.sum(dQ_dr * dr))
        thrust = float(np.sum(dT_dr * dr))
    else:
        torque = float(TRAPZ(dQ_dr, r))
        thrust = float(TRAPZ(dT_dr, r))

    power = float(omega * torque)
    p_avail = 0.5 * cfg.rho * np.pi * R**2 * U**3
    cp = power / p_avail
    ct = thrust / (0.5 * cfg.rho * np.pi * R**2 * U**2)

    return {
        "cp": float(cp),
        "ct": float(ct),
        "power": power,
        "torque": torque,
        "thrust": thrust,
        "a": a,
        "ap": ap,
        "phi_deg": np.degrees(phi),
        "alpha_deg": alpha_deg,
        "cl": cl,
        "cd": cd,
        "Re": re_final,
        "converged": converged,
        "iters": iters,
    }


def sweep_cp_lambda(
    cfg: RotorConfig,
    design: dict,
    polar_fn,
    pitch_offset_deg: float = 0.0,
    lam_sweep: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """固定幾何葉片於不同尖速比下的離設計點 Cp-lambda 與 Ct-lambda 掃描。"""
    if lam_sweep is None:
        lam_sweep = np.linspace(0.5, max(design["lam_design"] * 1.8, 7.0), 65)
    cp_vals = np.empty_like(lam_sweep, dtype=float)
    ct_vals = np.empty_like(lam_sweep, dtype=float)
    for i, lam in enumerate(lam_sweep):
        res = solve_bem(
            cfg,
            design["r"],
            design["chord"],
            design["theta_p"] + pitch_offset_deg,
            float(lam),
            polar_fn,
            dr=design.get("dr"),
        )
        cp_vals[i] = res["cp"]
        ct_vals[i] = res["ct"]
    return lam_sweep, cp_vals, ct_vals


def enforce_smooth_decreasing_chord(
    r: np.ndarray,
    chord_raw: np.ndarray,
    min_chord: float,
    max_chord: float,
    mode: str = "monotone_smooth",
) -> np.ndarray:
    """確保弦長由葉根往葉尖平滑遞減。"""
    c = np.clip(chord_raw.astype(float), min_chord, max_chord)

    if mode == "linear":
        # 做法 1：純線性錐形（最適合 H2D 列印、結構最穩）
        c_root = float(c[0])
        c_tip = float(min(c[-1], c_root))
        return np.interp(r, [r[0], r[-1]], [c_root, c_tip])

    # 做法 2：先禁止往外變寬 (cummin)，再用一次平滑移動平均消除折角，並再次確保遞減
    c_mono = np.minimum.accumulate(c)
    if len(c_mono) >= 3:
        c_sm = c_mono.copy()
        c_sm[1:-1] = 0.25 * c_mono[:-2] + 0.50 * c_mono[1:-1] + 0.25 * c_mono[2:]
        c_mono = np.minimum.accumulate(c_sm)

    return np.clip(c_mono, min_chord, max_chord)