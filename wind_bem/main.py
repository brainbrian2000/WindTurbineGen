"""main.py — 直接對接 WindBlade 專案結構與 H2D 製造限制"""
"""work with gemini"""
from pathlib import Path
import numpy as np

from bem_core import RotorConfig
from polar_io import load_airfoil_library
from optimizer import (
    optimize_design,
    plot_optimization_heatmap,
    plot_cp_curve,
    plot_blade_geometry,
    export_blade_csv,
)


def main():
    # ============================================================
    # 1. 自動對齊專案根目錄 (WindBlade/)
    # ============================================================
    SCRIPT_DIR = Path(__file__).resolve().parent
    ROOT_DIR = SCRIPT_DIR.parent

    # 直接指向 NeuralFoil 產出目錄，並只讀 M0.05 檔案
    COEFF_DIR = ROOT_DIR / "download_area" / "solver_outputs" / "turbine_polars"
    FILENAME_FILTER = "_M0.05_"

    # 若想改用原本 Airfoil Tools 下載的 XFOIL CSV (50k/100k/200k)，改用以下兩行：
    # COEFF_DIR = ROOT_DIR / "download_area" / "airfoil_coeff"
    # FILENAME_FILTER = None

    ORDER_CSV = SCRIPT_DIR / "airfoil_order.csv"
    OUTPUT_DIR = ROOT_DIR / "outputs"

    # 若尚未建立翼形排列檔，自動產生 (3段 SG6040 葉根 + 5段 SG6043 中尖)
    if not ORDER_CSV.exists():
        default_order = ["SG6040"] * 3 + ["SG6043"] * 5
        ORDER_CSV.write_text("\n".join(default_order) + "\n", encoding="utf-8")
        print(f"已自動建立翼形排列檔: {ORDER_CSV}")

    # ============================================================
    # 2. H2D 風機設計與最佳化參數
    # ============================================================
    cfg = RotorConfig(
        radius=0.30,                  # 淨展長 255 mm，可平放進 H2D
        r_hub_ratio=0.15,
        r_tip_ratio=1.00,
        n_sections=8,
        wind_speed=5.0,               # 設計風速 (m/s)
        rho=1.112,
        mu=1.81e-5,
        target_power=8.0,
        design_mode="glauert",
        use_tip_loss=True,
        use_hub_loss=True,
        use_viterna=True,
        viterna_aspect_ratio=10.0,
        use_du_selig=True,

        # --- H2D 製造與結構限制 ---
        max_solidity=0.75,
        min_chord=0.022,              # SG6043 (10%) 葉尖最小厚 >= 2.2 mm
        max_chord=0.090,              # 方便預留根部夾持與降低平放支撐量
    )

    BLADE_CANDIDATES = (3, 4)
    RPM_CANDIDATES = np.arange(500, 951, 50, dtype=float)
    PITCH_OFFSETS = np.arange(-4.0, 4.5, 1.0, dtype=float)
    MIN_POWER_W = 0.0

    # ============================================================
    # 3. 載入翼形極曲線
    # ============================================================
    tables = load_airfoil_library(
        COEFF_DIR,
        n_sections=cfg.n_sections,
        order_csv=ORDER_CSV,
        use_viterna=cfg.use_viterna,
        aspect_ratio=cfg.viterna_aspect_ratio,
        filename_filter=FILENAME_FILTER,
    )
    print(f"已載入 {len(tables)} 個剖面翼形: {[t.name for t in tables]}")

    # ============================================================
    # 4. 參數掃描與最佳化
    # ============================================================
    best, history = optimize_design(
        cfg,
        tables,
        blade_candidates=BLADE_CANDIDATES,
        rpm_candidates=RPM_CANDIDATES,
        pitch_offsets=PITCH_OFFSETS,
        min_power=MIN_POWER_W,
    )
    if best is None:
        raise RuntimeError(
            "沒有符合 H2D 限制的組合，請放寬 max_solidity、max_twist_deg 或 RPM 範圍。"
        )

    best_cfg = best["cfg"]
    best_design = best["design"]
    best_bem = best["bem"]
    dp = best["pitch_offset"]

    print("\n=== H2D 最佳設計結果 ===")
    print(f"葉片數 B       : {best['B']}")
    print(f"設計轉速       : {best['rpm']:.0f} RPM (TSR λ = {best['lam']:.2f})")
    print(f"葉尖安裝角     : {best_design['pitch_tip'] + dp:.2f}° (偏置 {dp:+.1f}°)")
    print(f"最大總扭轉角   : {np.max(best_design['twist']):.2f}°")
    print(f"最大實度 σ_max : {best['max_solidity']:.3f}")
    print(f"局部 Re 範圍   : {best['Re_range'][0]:.0f} ~ {best['Re_range'][1]:.0f}")
    print(f"設計點 Cp / P  : Cp = {best['cp']:.4f}, P = {best['power']:.2f} W, T = {best['thrust']:.2f} N")
    print(f"收斂狀態       : {best['converged']} ({best_bem['iters']} iters)")

    # ============================================================
    # 5. 輸出圖表與 CAD/Grasshopper CSV 到 ./outputs/
    # ============================================================
    plot_optimization_heatmap(history, best["B"], OUTPUT_DIR / "heatmap_rpm_pitch_cp.png")
    lam_pk, cp_pk = plot_cp_curve(best_cfg, best_design, tables, dp, OUTPUT_DIR / "cp_lambda.png")
    plot_blade_geometry(best_cfg, best_design, best_bem, dp, OUTPUT_DIR / "blade_geometry.png")
    export_blade_csv(best_cfg, best_design, best_bem, tables, dp, OUTPUT_DIR / "blade_geometry.csv")

    print(f"Off-design 峰值: λ = {lam_pk:.2f}, Cp_max = {cp_pk:.4f}")
    print(f"已輸出圖表與 blade_geometry.csv 至: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()