from __future__ import annotations
"""optimizer.py — 參數最佳化掃描、等高線熱圖、性能曲線繪圖與 CAD CSV 匯出"""
"""work with gemini"""

import csv
from dataclasses import replace
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from bem_core import RotorConfig, design_blade_with_re_loop, solve_bem, sweep_cp_lambda
from polar_io import make_polar_evaluator


def optimize_design(
    base_cfg: RotorConfig,
    tables: list,
    blade_candidates: tuple[int, ...] = (2, 3, 4, 5),
    rpm_candidates: np.ndarray | None = None,
    pitch_offsets: np.ndarray | None = None,
    min_power: float = 0.0,
) -> tuple[dict | None, list[dict]]:
    """自動掃描 (葉片數 B x 轉速 RPM x 槳距微調 Δθp)，找出最高 Cp 的可行組合。"""
    if rpm_candidates is None:
        rpm_candidates = np.arange(300, 1101, 50, dtype=float)
    if pitch_offsets is None:
        pitch_offsets = np.arange(-4.0, 4.5, 1.0, dtype=float)

    polar_fn = make_polar_evaluator(
        tables,
        use_du_selig=base_cfg.use_du_selig,
        correct_drag_3d=base_cfg.use_du_selig_drag,
    )

    best: dict | None = None
    history: list[dict] = []

    for B in blade_candidates:
        for rpm in rpm_candidates:
            cfg = replace(base_cfg, n_blades=int(B), rpm=float(rpm))
            design = design_blade_with_re_loop(cfg, tables, mode=cfg.design_mode)
            max_sigma = float(np.max(design["solidity"]))
            if max_sigma > cfg.max_solidity:
                continue
            # # 1 H2D 單件平放展長上限 (雙噴頭共用區 300 mm，預留葉根法蘭空間)
            # blade_span_mm = (cfg.radius * (1.0 - cfg.r_hub_ratio)) * 1000.0
            # if blade_span_mm > 280.0:
            #     continue

            # # 2 最大扭轉角上限 (減少平放列印底面支撐與懸垂量)
            # max_twist_deg = float(np.max(design["twist"]))
            # if max_twist_deg > 28.0:
            #     continue

            # 3 飛車離心力上限 (假設單片 100 g、質心 0.45R、飛車 1.8x 設計轉速)
            # omega_runaway = (rpm * 1.8) * 2.0 * np.pi / 60.0
            # fc_runaway_n = 0.100 * (0.45 * cfg.radius) * (omega_runaway ** 2)
            # if fc_runaway_n > 350.0:
            #     continue

            for dp in pitch_offsets:
                res = solve_bem(
                    cfg,
                    design["r"],
                    design["chord"],
                    design["theta_p"] + float(dp),
                    design["lam_design"],
                    polar_fn,
                    dr=design["dr"],
                )
                record = {
                    "B": int(B),
                    "rpm": float(rpm),
                    "lam": design["lam_design"],
                    "pitch_offset": float(dp),
                    "cp": res["cp"],
                    "power": res["power"],
                    "thrust": res["thrust"],
                    "max_solidity": max_sigma,
                    "Re_range": (float(np.min(res["Re"])), float(np.max(res["Re"]))),
                    "converged": res["converged"],
                    "cfg": cfg,
                    "design": design,
                    "bem": res,
                }
                history.append(record)
                if res["power"] >= min_power and (best is None or record["cp"] > best["cp"]):
                    best = record

    return best, history


def plot_optimization_heatmap(
    history: list[dict],
    target_B: int,
    save_path: Path = Path("outputs/heatmap_rpm_pitch_cp.png"),
) -> None:
    """針對指定葉片數 B，繪製 (RPM, 槳距角偏置, Cp) 等高線熱圖。"""
    sub = [h for h in history if h["B"] == target_B]
    if not sub:
        print(f"[跳過熱圖] B={target_B} 無符合實度限制的資料點")
        return

    rpms = np.array(sorted({h["rpm"] for h in sub}))
    pitches = np.array(sorted({h["pitch_offset"] for h in sub}))
    Z = np.full((len(pitches), len(rpms)), np.nan)

    rpm_idx = {v: i for i, v in enumerate(rpms)}
    pit_idx = {v: i for i, v in enumerate(pitches)}
    for h in sub:
        Z[pit_idx[h["pitch_offset"]], rpm_idx[h["rpm"]]] = h["cp"]

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    RR, PP = np.meshgrid(rpms, pitches)
    im = ax.contourf(RR, PP, Z, levels=16, cmap="viridis")
    cs = ax.contour(RR, PP, Z, levels=8, colors="white", linewidths=0.6, alpha=0.8)
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.3f")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(r"$C_p$")

    flat_idx = int(np.nanargmax(Z))
    pi, ri = np.unravel_index(flat_idx, Z.shape)
    ax.plot(rpms[ri], pitches[pi], "r*", markersize=13, label=f"Best Cp={Z[pi, ri]:.3f}")
    ax.legend(loc="best")
    ax.set_xlabel("Design Speed (RPM)")
    ax.set_ylabel(r"Pitch Offset $\Delta\theta_p$ (deg)")
    ax.set_title(f"Cp Optimization Map (B={target_B})")
    ax.grid(alpha=0.25)
    fig.savefig(save_path, dpi=250)
    plt.close(fig)


def plot_cp_curve(
    cfg: RotorConfig,
    design: dict,
    tables: list,
    pitch_offset_deg: float = 0.0,
    save_path: Path = Path("outputs/cp_lambda.png"),
) -> tuple[float, float]:
    """繪製真實離設計點 Cp-lambda 與 Ct-lambda 曲線，回傳 (lam_peak, cp_peak)。"""
    polar_fn = make_polar_evaluator(
        tables,
        use_du_selig=cfg.use_du_selig,
        correct_drag_3d=cfg.use_du_selig_drag,
    )
    lam_sweep, cp_vals, ct_vals = sweep_cp_lambda(cfg, design, polar_fn, pitch_offset_deg)
    idx_max = int(np.argmax(cp_vals))

    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax1 = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
    l1, = ax1.plot(lam_sweep, cp_vals, color="#1f77b4", linewidth=2.0, label=r"$C_p$")
    ax1.axvline(lam_sweep[idx_max], linestyle="--", color="r", linewidth=1.0)
    ax1.axhline(cp_vals[idx_max], linestyle="--", color="r", linewidth=1.0)
    ax1.set_xlabel(r"Tip-Speed Ratio $\lambda$")
    ax1.set_ylabel(r"$C_p$", color="#1f77b4")
    ax1.grid()

    ax2 = ax1.twinx()
    l2, = ax2.plot(lam_sweep, ct_vals, color="#ff7f0e", linestyle="-.", linewidth=1.4, label=r"$C_T$")
    ax2.set_ylabel(r"$C_T$", color="#ff7f0e")
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="best")

    ax1.set_title(
        rf"$C_p-\lambda$ Curve (B={cfg.n_blades}, R={cfg.radius:.2f} m, Pitch {pitch_offset_deg:+.1f}°)"
        f"\nPeak: λ={lam_sweep[idx_max]:.2f}, Cp={cp_vals[idx_max]:.3f}"
    )
    fig.savefig(save_path, dpi=250)
    plt.close(fig)
    return float(lam_sweep[idx_max]), float(cp_vals[idx_max])


def plot_blade_geometry(
    cfg: RotorConfig,
    design: dict,
    bem: dict,
    pitch_offset_deg: float = 0.0,
    save_path: Path = Path("outputs/blade_geometry.png"),
) -> None:
    """繪製弦長分佈、扭轉角分佈、實度與局部雷諾數檢核圖。"""
    r_ratio = design["r"] / cfg.radius
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(9.5, 6.2), constrained_layout=True)

    axs[0, 0].plot(r_ratio, design["chord"] * 1000.0, "o-", linewidth=1.8)
    axs[0, 0].set_ylabel("Chord (mm)")
    axs[0, 0].set_title("Chord Distribution")

    axs[0, 1].plot(r_ratio, design["theta_p"] + pitch_offset_deg, "o-", label=r"$\theta_p$ (abs)")
    axs[0, 1].plot(r_ratio, design["twist"], "s--", label=r"$\theta_t$ (rel to tip)")
    axs[0, 1].set_ylabel("Angle (deg)")
    axs[0, 1].set_title("Pitch & Twist Distribution")
    axs[0, 1].legend()

    axs[1, 0].plot(r_ratio, design["solidity"], "o-", color="#2ca02c")
    axs[1, 0].axhline(cfg.max_solidity, linestyle="--", color="r", linewidth=1.0, label="Limit")
    axs[1, 0].set_xlabel("r / R")
    axs[1, 0].set_ylabel(r"Solidity $\sigma$")
    axs[1, 0].set_title("Local Solidity")
    axs[1, 0].legend()

    axs[1, 1].plot(r_ratio, bem["Re"], "o-", color="#9467bd")
    axs[1, 1].set_xlabel("r / R")
    axs[1, 1].set_ylabel("Reynolds Number")
    axs[1, 1].set_title("Local Re at Design Point")

    for ax in axs.flat:
        ax.grid()
    fig.savefig(save_path, dpi=250)
    plt.close(fig)


def export_blade_csv(
    cfg: RotorConfig,
    design: dict,
    bem: dict,
    tables: list,
    pitch_offset_deg: float = 0.0,
    csv_path: Path = Path("outputs/blade_geometry.csv"),
) -> None:
    """輸出 CAD / Grasshopper 可直接讀取的葉片各剖面參數表。"""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "section_id", "airfoil", "r_m", "r_over_R", "chord_mm",
            "theta_p_abs_deg", "twist_rel_tip_deg", "alpha_design_deg",
            "cl", "cd", "Re", "solidity", "axial_a", "tang_ap",
        ])
        for i in range(cfg.n_sections):
            writer.writerow([
                i,
                tables[i].name,
                f"{design['r'][i]:.5f}",
                f"{design['r'][i] / cfg.radius:.4f}",
                f"{design['chord'][i] * 1000.0:.3f}",
                f"{design['theta_p'][i] + pitch_offset_deg:.3f}",
                f"{design['twist'][i]:.3f}",
                f"{bem['alpha_deg'][i]:.3f}",
                f"{bem['cl'][i]:.4f}",
                f"{bem['cd'][i]:.5f}",
                f"{bem['Re'][i]:.0f}",
                f"{design['solidity'][i]:.4f}",
                f"{bem['a'][i]:.4f}",
                f"{bem['ap'][i]:.4f}",
            ])