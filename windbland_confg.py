from dataclasses import dataclass, replace
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. 集中管理所有可調參數
# ============================================================
@dataclass
class RotorConfig:
    radius: float = 0.30          # 葉輪半徑 R (m)
    r_hub_ratio: float = 0.15     # 葉根比例 r_hub / R
    r_tip_ratio: float = 0.90     # 計算外緣比例 r_tip / R
    n_sections: int = 8           # 剖面數量
    n_blades: int = 3             # 葉片數 B（建議與 Prandtl 損失統一使用）
    wind_speed: float = 5.0       # 設計風速 U_inf (m/s)
    rpm: float = 600.0            # 設計轉速 (RPM)；原本 180 RPM 對應 TSR 僅 1.13
    rho: float = 1.112            # 空氣密度 (kg/m^3)
    mu: float = 1.81e-5           # 空氣動力黏滯係數 (Pa·s)
    target_power: float = 8.0     # 目標輸出功率 (W)
    use_tip_loss: bool = True
    use_hub_loss: bool = True
    max_solidity: float = 0.85    # 實度上限 (避免葉根弦長過寬/葉片重疊)
    min_chord: float = 0.015      # 最小可製造弦長 (m)
    max_chord: float = 0.15       # 最大可製造弦長 (m)


trapz_fn = getattr(np, "trapezoid", np.trapz)


# ============================================================
# 2. 安全讀取翼形極曲線 (避免 os.listdir 順序錯亂)
# ============================================================
def load_polar_csv(csv_path: Path, skiprows: int = 11):
    """讀取單一翼形 polar CSV，回傳 (alpha_deg, cl, cd) 與最佳 L/D 點"""
    data = np.loadtxt(csv_path, skiprows=skiprows, delimiter=",")
    alpha_deg, cl, cd = data[:, 0], data[:, 1], data[:, 2]
    # 依攻角排序並確保 cd > 0
    order = np.argsort(alpha_deg)
    alpha_deg, cl, cd = alpha_deg[order], cl[order], np.maximum(cd[order], 1e-6)
    ld = cl / cd
    best_idx = int(np.argmax(ld))
    return {
        "name": csv_path.stem,
        "alpha": alpha_deg,
        "cl": cl,
        "cd": cd,
        "alpha_opt": float(alpha_deg[best_idx]),
        "cl_opt": float(cl[best_idx]),
        "cd_opt": float(cd[best_idx]),
        "ld_max": float(ld[best_idx]),
    }


def make_polar_interp(polars: list[dict]):
    """建立各剖面的極曲線內插函式 (超越表格範圍會維持端點值，實務上建議補 Viterna 外插)"""
    def polar_fn(alpha_query: np.ndarray):
        cl_out = np.empty_like(alpha_query, dtype=float)
        cd_out = np.empty_like(alpha_query, dtype=float)
        for i, p in enumerate(polars):
            cl_out[i] = np.interp(alpha_query[i], p["alpha"], p["cl"])
            cd_out[i] = np.interp(alpha_query[i], p["alpha"], p["cd"])
        return cl_out, np.maximum(cd_out, 1e-6)
    return polar_fn


# ============================================================
# 3. 物理核心：Prandtl 損失、葉片設計與離設計點 BEM 求解器
# ============================================================
def prandtl_loss(
    phi: np.ndarray, r: np.ndarray, R: float, r_hub: float, B: int,
    use_tip: bool = True, use_hub: bool = True
) -> np.ndarray:
    sin_phi = np.maximum(np.abs(np.sin(phi)), 1e-6)
    F = np.ones_like(r, dtype=float)
    if use_tip:
        f_tip = (B / 2.0) * (R - r) / (r * sin_phi)
        F *= (2.0 / np.pi) * np.arccos(np.clip(np.exp(-np.clip(f_tip, 0, 50)), -1.0, 1.0))
    if use_hub:
        f_hub = (B / 2.0) * (r - r_hub) / (r_hub * sin_phi)
        F *= (2.0 / np.pi) * np.arccos(np.clip(np.exp(-np.clip(f_hub, 0, 50)), -1.0, 1.0))
    return np.maximum(F, 1e-4)


def design_blade(
    cfg: RotorConfig, alpha_opt: np.ndarray, cl_opt: np.ndarray, mode: str = "glauert"
) -> dict:
    """mode='glauert' 為最佳功率設計；mode='target_cp' 為依目標功率反推之動量一致設計"""
    omega = cfg.rpm * 2.0 * np.pi / 60.0
    lam = omega * cfg.radius / cfg.wind_speed
    r_hub = cfg.r_hub_ratio * cfg.radius
    r = np.linspace(r_hub, cfg.r_tip_ratio * cfg.radius, cfg.n_sections)
    lam_r = r * lam / cfg.radius

    if mode == "glauert":
        phi = (2.0 / 3.0) * np.arctan(1.0 / lam_r)
        chord = (8.0 * np.pi * r / (cfg.n_blades * cl_opt)) * (1.0 - np.cos(phi))
    elif mode == "target_cp":
        p_avail = 0.5 * cfg.rho * np.pi * cfg.radius**2 * cfg.wind_speed**3
        cp_req = cfg.target_power / p_avail
        if cp_req > 16.0 / 27.0:
            raise ValueError(f"目標 Cp={cp_req:.3f} 超過 Betz 極限 (0.593)")
        # 選取 0 <= a <= 1/3 的物理根，避免無窮迴圈
        a_grid = np.linspace(0.0, 1.0 / 3.0, 10001)
        a = a_grid[int(np.argmin(np.abs(4.0 * a_grid * (1.0 - a_grid)**2 - cp_req)))]
        # a' 的精確解析解
        ap = 0.5 * (-1.0 + np.sqrt(1.0 + 4.0 * a * (1.0 - a) / lam_r**2))
        phi = np.arctan((1.0 - a) / ((1.0 + ap) * lam_r))
        # 與目標 a 一致的動量弦長公式
        chord = (
            (8.0 * np.pi * r / (cfg.n_blades * cl_opt))
            * (a / (1.0 - a))
            * (np.sin(phi)**2 / np.cos(phi))
        )
    else:
        raise ValueError("mode 僅支援 'glauert' 或 'target_cp'")

    # 限制弦長在可製造範圍內
    chord = np.clip(chord, cfg.min_chord, cfg.max_chord)

    theta_p = np.degrees(phi) - alpha_opt
    pitch_tip = float(np.min(theta_p))
    twist = theta_p - pitch_tip

    solidity = cfg.n_blades * chord / (2.0 * np.pi * r)
    W_approx = np.sqrt(cfg.wind_speed**2 + (omega * r)**2)
    Re_approx = cfg.rho * W_approx * chord / cfg.mu

    return {
        "r": r,
        "lam_design": lam,
        "chord": chord,
        "theta_p": theta_p,
        "pitch_tip": pitch_tip,
        "twist": twist,
        "solidity": solidity,
        "Re_approx": Re_approx,
    }


def solve_bem(
    cfg: RotorConfig,
    r: np.ndarray,
    chord: np.ndarray,
    theta_p_deg: np.ndarray,
    lam: float,
    polar_fn,
    max_iter: int = 200,
    tol: float = 1e-5,
) -> dict:
    """固定幾何葉片在指定 TSR 下的 BEM 迭代求解 (含 Prandtl 損失與 Spera 高推力修正)"""
    B = cfg.n_blades
    R = cfg.radius
    r_hub = cfg.r_hub_ratio * R
    U = cfg.wind_speed
    omega = lam * U / R
    sigma = B * chord / (2.0 * np.pi * r)
    r_eff = np.clip(r, r_hub * 1.001, R * 0.999)
    lam_r = omega * r / U

    a = np.full_like(r, 0.2, dtype=float)
    ap = np.zeros_like(r, dtype=float)
    relax = 0.3
    ac = 0.2  # Spera 高推力修正轉折點

    for _ in range(max_iter):
        phi = np.clip(np.arctan2(1.0 - a, (1.0 + ap) * lam_r), 1e-4, np.pi / 2.0 - 1e-4)
        alpha_deg = np.degrees(phi) - theta_p_deg
        cl, cd = polar_fn(alpha_deg)

        Cn = cl * np.cos(phi) + cd * np.sin(phi)
        Ct = cl * np.sin(phi) - cd * np.cos(phi)
        F = prandtl_loss(phi, r_eff, R, r_hub, B, cfg.use_tip_loss, cfg.use_hub_loss)

        K = 4.0 * F * np.sin(phi)**2 / np.maximum(sigma * np.maximum(Cn, 1e-6), 1e-9)
        a_std = 1.0 / (K + 1.0)
        disc = (K * (1.0 - 2.0 * ac) + 2.0)**2 + 4.0 * (K * ac**2 - 1.0)
        a_high = 0.5 * (2.0 + K * (1.0 - 2.0 * ac) - np.sqrt(np.maximum(disc, 0.0)))
        a_new = np.clip(np.where(a_std <= ac, a_std, a_high), -0.5, 0.95)

        denom = 4.0 * F * np.sin(phi) * np.cos(phi) - sigma * Ct
        ap_new = np.clip(np.where(np.abs(denom) > 1e-6, (sigma * Ct) / denom, 0.0), -0.5, 2.0)

        err = max(np.max(np.abs(a_new - a)), np.max(np.abs(ap_new - ap)))
        a = (1.0 - relax) * a + relax * a_new
        ap = (1.0 - relax) * ap + relax * ap_new
        if err < tol:
            break

    phi = np.clip(np.arctan2(1.0 - a, (1.0 + ap) * lam_r), 1e-4, np.pi / 2.0 - 1e-4)
    alpha_deg = np.degrees(phi) - theta_p_deg
    cl, cd = polar_fn(alpha_deg)
    Cn = cl * np.cos(phi) + cd * np.sin(phi)
    Ct = cl * np.sin(phi) - cd * np.cos(phi)
    W2 = (U * (1.0 - a))**2 + (omega * r * (1.0 + ap))**2

    dQ_dr = 0.5 * cfg.rho * W2 * B * chord * Ct * r
    dT_dr = 0.5 * cfg.rho * W2 * B * chord * Cn
    power = float(omega * trapz_fn(dQ_dr, r))
    thrust = float(trapz_fn(dT_dr, r))
    p_avail = 0.5 * cfg.rho * np.pi * R**2 * U**3
    cp = power / p_avail
    Re_local = cfg.rho * np.sqrt(W2) * chord / cfg.mu

    return {
        "cp": cp, "power": power, "thrust": thrust,
        "a": a, "ap": ap, "alpha_deg": alpha_deg, "Re": Re_local,
    }


# ============================================================
# 4. 自動化搜尋最佳設計區間 (葉片數 x 轉速 x 槳距微調)
# ============================================================
def optimize_design(
    base_cfg: RotorConfig,
    polars: list[dict],
    blade_candidates=(2, 3, 5),
    rpm_candidates=np.arange(200, 1201, 100),
    pitch_offsets=np.arange(-3.0, 3.5, 1.0),
):
    alpha_opt = np.array([p["alpha_opt"] for p in polars])
    cl_opt = np.array([p["cl_opt"] for p in polars])
    polar_fn = make_polar_interp(polars)

    best = None
    history = []
    for B in blade_candidates:
        for rpm in rpm_candidates:
            cfg = replace(base_cfg, n_blades=int(B), rpm=float(rpm))
            design = design_blade(cfg, alpha_opt, cl_opt, mode="glauert")
            # 檢查葉片實度，排除會過度擁擠或互撞的組合
            if np.max(design["solidity"]) > cfg.max_solidity:
                continue
            for dp in pitch_offsets:
                res = solve_bem(
                    cfg, design["r"], design["chord"],
                    design["theta_p"] + dp, design["lam_design"], polar_fn
                )
                record = {
                    "B": int(B), "rpm": float(rpm), "lam": design["lam_design"],
                    "pitch_offset": float(dp), "cp": res["cp"], "power": res["power"],
                    "max_solidity": float(np.max(design["solidity"])),
                    "Re_range": (float(np.min(res["Re"])), float(np.max(res["Re"]))),
                    "cfg": cfg, "design": design, "bem": res,
                }
                history.append(record)
                if best is None or record["cp"] > best["cp"]:
                    best = record
    return best, history


def plot_cp_curve(cfg: RotorConfig, design: dict, polars: list[dict], pitch_offset: float = 0.0):
    polar_fn = make_polar_interp(polars)
    lam_sweep = np.linspace(0.5, max(design["lam_design"] * 1.8, 6.0), 60)
    cp_vals = [
        solve_bem(cfg, design["r"], design["chord"],
                  design["theta_p"] + pitch_offset, l, polar_fn)["cp"]
        for l in lam_sweep
    ]
    cp_vals = np.array(cp_vals)
    idx_max = int(np.argmax(cp_vals))

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.plot(lam_sweep, cp_vals, linewidth=2)
    ax.axvline(lam_sweep[idx_max], linestyle="--", color="r", linewidth=1)
    ax.axhline(cp_vals[idx_max], linestyle="--", color="r", linewidth=1)
    ax.set_xlabel(r"$\lambda$ (Tip-Speed Ratio)")
    ax.set_ylabel(r"$C_p$")
    ax.set_title(
        rf"$C_p-\lambda$ (B={cfg.n_blades}, Pitch offset={pitch_offset:+.1f}°)"
        f"\nPeak: λ={lam_sweep[idx_max]:.2f}, Cp={cp_vals[idx_max]:.3f}"
    )
    ax.grid()
    fig.savefig("Cp_lambda_bem.png", dpi=300)
    plt.close(fig)