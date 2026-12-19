"""run_airfoil_neuralfoil.py — 純 Python 版翼形極曲線分析 (NeuralFoil)

特點：
- 免安裝 xfoil / SU2_CFD / XQuartz，可在 Apple Silicon Mac 直接執行
- 自動掃描 ./airfoil_coeff/ (及備援 ./airfoil_profile/) 內的 .dat / .csv / .txt 翼形座標
- 輸出單張比較圖 (by_case/) 與同 Mach 深淺色疊圖 (by_mach/)
- 匯出可直接餵給 wind_bem/polar_io.py 的標準 CSV 與 best_airfoil_summary.csv
"""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import neuralfoil as nf
import numpy as np


# ============================================================
# 1. 集中參數設定區 (平時只需修改這裡)
# ============================================================
@dataclass
class SweepConfig:
    input_dir: Path = Path("./airfoil_coeff")
    fallback_profile_dir: Path = Path("./airfoil_profile")
    output_dir: Path = Path("./solver_outputs")
    turbine_export_dir: Path = Path("./solver_outputs/turbine_polars")

    # 建議先抓小風機常用低次音速與低 Re 範圍
    mach_list: tuple[float, ...] = (0.01,0.05)
    # re_list: tuple[float, ...] = (25_000.0, 50_000.0, 100_000.0)
    re_list: tuple[float, ...] = (
    15_000.0, 20_000.0, 30_000.0, 40_000.0,
    50_000.0, 65_000.0, 80_000.0, 100_000.0, 120_000.0)
    alpha_start: float = -4.0
    alpha_end: float = 16.0
    alpha_step: float = 1.0

    # NeuralFoil 設定
    ncrit: float = 5.0                # 3DP / 戶外紊流建議 5；乾淨風洞可用 9
    model_size: str = "xlarge"        # 速度與精度平衡：medium / large / xlarge / xxlarge


SOLVER_NAME = "NeuralFoil"
SOLVER_COLOR = "#1f77b4"              # 藍色系；不同 Re 用透明度深淺區分


# ============================================================
# 2. 翼形座標讀取與轉成標準 Selig .dat
# ============================================================
def load_airfoil_coords(path: Path) -> np.ndarray | None:
    """讀取翼形座標檔 (.dat / .csv / .txt)；若為極曲線 CSV 則略過。"""
    lines = path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
    head_text = "\n".join(lines[:20]).lower()
    if "alpha" in head_text and ("cl" in head_text or "cd" in head_text):
        return None

    pts = []
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split(",") if "," in s else s.split()
        if len(parts) < 2:
            continue
        try:
            x_v, y_v = float(parts[0]), float(parts[1])
        except ValueError:
            continue
        if math.isfinite(x_v) and math.isfinite(y_v):
            pts.append((x_v, y_v))

    if len(pts) < 10:
        return None
    arr = np.array(pts, dtype=float)
    if np.max(np.abs(arr[:, 0])) > 2.0:
        arr /= 100.0
    return arr


def save_selig_dat(name: str, coords: np.ndarray, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"{name}\n")
        for x_v, y_v in coords:
            f.write(f"  {x_v:10.6f}  {y_v:10.6f}\n")
    return out_path


def discover_airfoils(cfg: SweepConfig) -> dict[str, Path]:
    search_dirs = [cfg.input_dir]
    if cfg.fallback_profile_dir.exists() and cfg.fallback_profile_dir != cfg.input_dir:
        search_dirs.append(cfg.fallback_profile_dir)

    found: dict[str, Path] = {}
    cache_dir = cfg.output_dir / "_dat_cache"
    for d in search_dirs:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in {".dat", ".csv", ".txt"}:
                continue
            coords = load_airfoil_coords(p)
            if coords is None:
                continue
            name = p.stem.replace("-il", "").upper()
            if name not in found:
                found[name] = save_selig_dat(name, coords, cache_dir / f"{name}.dat")
    return found


# ============================================================
# 3. NeuralFoil 執行與可壓縮修正 (Karman-Tsien)
# ============================================================
def _karman_tsien_factor(cl_inc: np.ndarray, mach: float) -> np.ndarray:
    """低次音速 Karman-Tsien 升力可壓縮性修正 (M < 0.6)。"""
    m = float(np.clip(mach, 0.0, 0.65))
    if m < 0.05:
        return cl_inc
    beta = math.sqrt(1.0 - m * m)
    denom = beta + (m * m / (1.0 + beta)) * (cl_inc / 2.0)
    return cl_inc / np.maximum(denom, 0.2)


def run_neuralfoil_case(
    dat_path: Path,
    mach: float,
    re_val: float,
    cfg: SweepConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    alphas = np.arange(cfg.alpha_start, cfg.alpha_end + 1e-9, cfg.alpha_step)
    res = nf.get_aero_from_dat_file(
        filename=str(dat_path),
        alpha=alphas,
        Re=re_val,
        n_crit=cfg.ncrit,
        model_size=cfg.model_size,
    )
    cl_inc = np.asarray(res["CL"], dtype=float)
    cd = np.maximum(np.asarray(res["CD"], dtype=float), 1e-6)
    conf = np.asarray(res.get("analysis_confidence", np.ones_like(alphas)), dtype=float)

    cl = _karman_tsien_factor(cl_inc, mach)
    return alphas, cl, cd, conf


# ============================================================
# 4. 繪圖與 CSV 匯出
# ============================================================
def _re_alpha(re_val: float, re_list: tuple[float, ...]) -> float:
    """依 Re 大小對應透明度：低 Re 淺、高 Re 深。"""
    if len(re_list) == 1:
        return 0.95
    lo, hi = min(re_list), max(re_list)
    if hi <= lo:
        return 0.95
    t = (math.log10(re_val) - math.log10(lo)) / (math.log10(hi) - math.log10(lo))
    return float(0.32 + 0.68 * np.clip(t, 0.0, 1.0))


def plot_single_case(
    airfoil: str,
    mach: float,
    re_val: float,
    a: np.ndarray,
    cl: np.ndarray,
    cd: np.ndarray,
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)
    axes[0].plot(a, cl, "-o", markersize=3.5, color=SOLVER_COLOR, linewidth=1.8, label=SOLVER_NAME)
    axes[1].plot(a, cd, "-o", markersize=3.5, color=SOLVER_COLOR, linewidth=1.8, label=SOLVER_NAME)
    axes[2].plot(a, cl / cd, "-o", markersize=3.5, color=SOLVER_COLOR, linewidth=1.8, label=SOLVER_NAME)

    axes[0].set_ylabel(r"$C_L$")
    axes[0].set_title(r"$C_L$ vs $\alpha$")
    axes[1].set_ylabel(r"$C_D$")
    axes[1].set_title(r"$C_D$ vs $\alpha$")
    axes[2].set_ylabel(r"$C_L / C_D$")
    axes[2].set_title(r"$C_L/C_D$ vs $\alpha$")
    for ax in axes:
        ax.set_xlabel(r"Angle of Attack $\alpha$ (deg)")
        ax.grid(alpha=0.35)
        ax.legend()

    fig.suptitle(
        f"{airfoil} | Mach = {mach:.2f} | Re = {int(re_val):,} | Solver: {SOLVER_NAME}",
        fontsize=13,
        fontweight="bold",
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def plot_mach_overview(
    airfoil: str,
    mach: float,
    re_list: tuple[float, ...],
    entries: list[tuple[float, np.ndarray, np.ndarray, np.ndarray]],
    save_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.6), constrained_layout=True)

    for re_v, a, cl, cd in sorted(entries, key=lambda x: x[0]):
        opacity = _re_alpha(re_v, re_list)
        label = f"{SOLVER_NAME} | Re={int(re_v):,}"
        axes[0].plot(a, cl, "-", color=SOLVER_COLOR, alpha=opacity, linewidth=2.0, label=label)
        axes[1].plot(a, cd, "-", color=SOLVER_COLOR, alpha=opacity, linewidth=2.0, label=label)
        axes[2].plot(a, cl / cd, "-", color=SOLVER_COLOR, alpha=opacity, linewidth=2.0, label=label)

    axes[0].set_ylabel(r"$C_L$")
    axes[0].set_title(r"$C_L$ vs $\alpha$")
    axes[1].set_ylabel(r"$C_D$")
    axes[1].set_title(r"$C_D$ vs $\alpha$")
    axes[2].set_ylabel(r"$C_L / C_D$")
    axes[2].set_title(r"$C_L/C_D$ vs $\alpha$")
    for ax in axes:
        ax.set_xlabel(r"Angle of Attack $\alpha$ (deg)")
        ax.grid(alpha=0.35)
    axes[2].legend(fontsize=8.5, loc="best")

    fig.suptitle(
        f"{airfoil} | Mach = {mach:.2f} | Solver: {SOLVER_NAME} (Opacity = Re)",
        fontsize=12.5,
        fontweight="bold",
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def export_for_turbine(
    airfoil: str,
    mach: float,
    re_val: float,
    a: np.ndarray,
    cl: np.ndarray,
    cd: np.ndarray,
    conf: np.ndarray,
    export_root: Path,
) -> dict:
    folder = export_root / airfoil
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / f"{airfoil}_{SOLVER_NAME}_M{mach:.2f}_Re{int(re_val)}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Solver", SOLVER_NAME])
        w.writerow(["Airfoil", airfoil])
        w.writerow(["Mach", f"{mach:.4f}"])
        w.writerow(["Reynolds number", int(round(re_val))])
        w.writerow(["Alpha", "Cl", "Cd", "Confidence"])
        for ai, cli, cdi, cfi in zip(a, cl, cd, conf):
            w.writerow([f"{ai:.2f}", f"{cli:.5f}", f"{cdi:.6f}", f"{cfi:.3f}"])

    ld = cl / np.maximum(cd, 1e-6)
    bi = int(np.argmax(ld))
    return {
        "airfoil": airfoil,
        "solver": SOLVER_NAME,
        "mach": mach,
        "re": int(round(re_val)),
        "alpha_opt_deg": float(a[bi]),
        "cl_opt": float(cl[bi]),
        "cd_opt": float(cd[bi]),
        "ld_max": float(ld[bi]),
        "min_confidence": float(np.min(conf)),
        "csv_path": str(csv_path),
    }


def main():
    cfg = SweepConfig()
    airfoils = discover_airfoils(cfg)
    if not airfoils:
        raise SystemExit(
            f"在 {cfg.input_dir}（或 {cfg.fallback_profile_dir}）找不到翼形座標檔 (.dat / .csv)。"
        )

    summary_rows = []
    plots_dir = cfg.output_dir / "plots"

    for name, dat_path in airfoils.items():
        for mach in cfg.mach_list:
            mach_entries = []
            for re_val in cfg.re_list:
                a, cl, cd, conf = run_neuralfoil_case(dat_path, mach, re_val, cfg)
                if np.min(conf) < 0.7:
                    print(f"[提醒] {name} M={mach:.2f} Re={int(re_val)} 最低信心分數 = {np.min(conf):.2f}")

                plot_single_case(
                    name, mach, re_val, a, cl, cd,
                    plots_dir / "by_case" / f"{name}_M{mach:.2f}_Re{int(re_val)}.png",
                )
                mach_entries.append((re_val, a, cl, cd))
                summary_rows.append(
                    export_for_turbine(name, mach, re_val, a, cl, cd, conf, cfg.turbine_export_dir)
                )

            plot_mach_overview(
                name, mach, cfg.re_list, mach_entries,
                plots_dir / "by_mach" / f"{name}_M{mach:.2f}_overview.png",
            )

    summary_path = cfg.turbine_export_dir / "best_airfoil_summary.csv"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"完成！已輸出 {len(summary_rows)} 組風機極曲線 CSV、圖表與摘要表至: {cfg.output_dir.resolve()}")


if __name__ == "__main__":
    main()