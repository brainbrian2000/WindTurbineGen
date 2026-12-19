"""main.py — 整合翼形排列設定、自動下載、極曲線求解與 H2D 葉片最佳化"""
from pathlib import Path
import subprocess
import sys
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

# ============================================================
# 集中設定：翼形排列順序（從葉根 -> 葉尖）
# ============================================================
# 例：3 段 SG6040（葉根）+ 7 段 SG6043（中段～葉尖），共 10 段
AIRFOIL_ORDER = ["SG6040"] * 3 + ["SG6043"] * 7

cfg = RotorConfig(
    radius=0.50,
    r_hub_ratio=0.15,
    r_tip_ratio=1.00,
    n_sections=len(AIRFOIL_ORDER),   # 自動對齊上方 AIRFOIL_ORDER 長度
    wind_speed=2.5,                   # 設計風速 (m/s)
    rho=1.112,
    mu=1.81e-5,
    target_power=0.0,                 # glauert 模式下不使用，僅正向最大化 Cp
    design_mode="glauert",
    use_tip_loss=True,
    use_hub_loss=True,
    use_viterna=True,
    viterna_aspect_ratio=10.0,
    use_du_selig=True,
    # --- H2D 製造與結構限制 ---
    max_solidity=0.75,
    min_chord=0.022,                  # SG6043 (10%) 葉尖最小厚 >= 2.2 mm
    max_chord=0.090,                  # 方便預留根部夾持與降低平放支撐量
    relax=0.10,          # 原本 0.30，降到 0.10~0.15 可大幅抑制高實度振盪
    re_relax=0.25,       # 原本 0.50，降低 Re 更新幅度避免極曲線切換抖動
    max_iter=600,        # 原本 200，步長變小後需要多一點迭代次數
    tol=1e-4,            # 原本 1e-5，1e-4 對 Cp/功率計算已非常夠用
)
BLADE_CANDIDATES = (3,4,5,6,7)
RPM_CANDIDATES = np.arange(100, 951, 50, dtype=float)
# PITCH_OFFSETS = np.arange(-4.0, 4.5, 1.0, dtype=float)
PITCH_OFFSETS = np.arange(0.0, 4.5, 1.0, dtype=float)
MIN_POWER_W = 0.0
# 若想全葉片共用同一組翼形，改成：
# AIRFOIL_ORDER = ["SG6043"] * 10

# 前置流程開關（需要強制重抓或重算時改成 True 即可）
FORCE_DOWNLOAD = False
FORCE_SOLVE = False

# 極曲線檔案過濾關鍵字（使用 NeuralFoil 產出的 M0.05 檔案）
FILENAME_FILTER = "_M0.05_"


def run_stage_script(script_path: Path, cwd: Path, label: str) -> None:
    """使用當前 Python 環境執行 download_area/ 下的前置腳本。"""
    if not script_path.exists():
        raise FileNotFoundError(f"找不到{label}腳本: {script_path}")
    print(f"\n[執行中] {label}: {script_path.name} (cwd={cwd})")
    subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(cwd),
        check=True,
    )
    print(f"[完成] {label}")


def has_profile_dat(profile_dir: Path, airfoil_name: str) -> bool:
    """檢查 airfoil_profile/ 是否已存在該翼形的座標檔。"""
    if not profile_dir.exists():
        return False
    target = airfoil_name.lower()
    return any(
        p.is_file()
        and p.suffix.lower() in {".dat", ".txt", ".csv"}
        and target in p.stem.lower()
        for p in profile_dir.iterdir()
    )


def has_solver_polars(coeff_dir: Path, airfoil_name: str, filename_filter: str | None) -> bool:
    """檢查 solver_outputs/turbine_polars/<翼形>/ 是否已有符合過濾條件的極曲線檔。"""
    folder = coeff_dir / airfoil_name
    if not folder.exists() or not folder.is_dir():
        return False
    return any(
        p.is_file()
        and p.suffix.lower() in {".csv", ".txt", ".pol"}
        and (filename_filter is None or filename_filter.lower() in p.name.lower())
        for p in folder.iterdir()
    )


def ensure_airfoil_data(
    download_dir: Path,
    profile_dir: Path,
    coeff_dir: Path,
    required_airfoils: list[str],
    filename_filter: str | None = "_M0.05_",
    force_download: bool = False,
    force_solve: bool = False,
) -> None:
    """先偵測缺少的檔案，有必要時才依序呼叫 dl.py 與 run_airfoil_solvers.py。"""
    dl_script = download_dir / "dl.py"
    solver_script = download_dir / "run_airfoil_solvers.py"

    # 1. 偵測並視需要執行 dl.py
    missing_profiles = [nm for nm in required_airfoils if not has_profile_dat(profile_dir, nm)]
    did_download = False
    if force_download or missing_profiles:
        reason = "強制更新" if force_download else f"缺少翼形座標 {missing_profiles}"
        print(f"[偵測] {reason}，準備執行 dl.py ...")
        run_stage_script(dl_script, cwd=download_dir, label="下載翼形資料 (dl.py)")
        did_download = True
    else:
        print(f"[偵測] 所有翼形座標皆已存在 {required_airfoils}，跳過 dl.py")

    # 2. 偵測並視需要執行 run_airfoil_solvers.py
    missing_polars = [
        nm for nm in required_airfoils if not has_solver_polars(coeff_dir, nm, filename_filter)
    ]
    if force_solve or did_download or missing_polars:
        reason = (
            "強制重算"
            if force_solve
            else ("剛完成下載" if did_download else f"缺少極曲線 {missing_polars}")
        )
        print(f"[偵測] {reason}，準備執行 run_airfoil_solvers.py ...")
        run_stage_script(
            solver_script,
            cwd=download_dir,
            label="求解極曲線 (run_airfoil_solvers.py)",
        )
    else:
        print(f"[偵測] 所有極曲線皆已存在 {required_airfoils}，跳過 run_airfoil_solvers.py")


def main():
    # ============================================================
    # 1. 專案路徑與自動資料準備
    # ============================================================
    SCRIPT_DIR = Path(__file__).resolve().parent
    ROOT_DIR = SCRIPT_DIR.parent

    DOWNLOAD_DIR = ROOT_DIR / "download_area"
    PROFILE_DIR = DOWNLOAD_DIR / "airfoil_profile"
    COEFF_DIR = DOWNLOAD_DIR / "solver_outputs" / "turbine_polars"

    # 若想改用原本 Airfoil Tools 下載的 XFOIL CSV (50k/100k/200k)，改用以下兩行：
    # COEFF_DIR = DOWNLOAD_DIR / "airfoil_coeff"
    # filename_filter = None

    ORDER_CSV = SCRIPT_DIR / "airfoil_order.csv"
    OUTPUT_DIR = ROOT_DIR / "outputs"

    # 依檔案上方的 AIRFOIL_ORDER 同步寫入 airfoil_order.csv
    ORDER_CSV.write_text("\n".join(AIRFOIL_ORDER) + "\n", encoding="utf-8")

    # 取得去重複後的翼形清單，供偵測 dl.py / run_airfoil_solvers.py
    required_airfoils = list(dict.fromkeys(AIRFOIL_ORDER))
    ensure_airfoil_data(
        download_dir=DOWNLOAD_DIR,
        profile_dir=PROFILE_DIR,
        coeff_dir=COEFF_DIR,
        required_airfoils=required_airfoils,
        filename_filter=FILENAME_FILTER,
        force_download=FORCE_DOWNLOAD,
        force_solve=FORCE_SOLVE,
    )

    # ============================================================
    # 2. H2D 風機設計與最佳化參數
    # ============================================================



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

'''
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
        default_order = ["SG6040"] * 4 + ["SG6043"] * 6
        ORDER_CSV.write_text("\n".join(default_order) + "\n", encoding="utf-8")
        print(f"已自動建立翼形排列檔: {ORDER_CSV}")

    # ============================================================
    # 2. H2D 風機設計與最佳化參數
    # ============================================================
    cfg = RotorConfig(
        radius=0.40,                  # 淨展長 255 mm，可平放進 H2D
        r_hub_ratio=0.15,
        r_tip_ratio=1.00,
        n_sections=10,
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

    '''