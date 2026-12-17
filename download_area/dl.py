from pathlib import Path
import time
import urllib.request

AIRFOILS = ["sg6040-il", "sg6043-il", "sd7062-il", "naca4415-il"]
RE_LIST = [50000, 100000, 200000]  # Airfoil Tools 常見內建 Re
NCRIT_SUFFIX = "-n5"               # "" 為預設 Ncrit=9；"-n5" 適合 3DP/戶外紊流

profile_dir = Path("./airfoil_profile")
coeff_dir = Path("./airfoil_coeff")
profile_dir.mkdir(exist_ok=True)
coeff_dir.mkdir(exist_ok=True)

for af in AIRFOILS:
    # 1) 下載 Selig 格式座標檔 (.dat)
    dat_url = f"http://airfoiltools.com/airfoil/seligdatfile?airfoil={af}"
    dat_path = profile_dir / f"{af}.dat"
    urllib.request.urlretrieve(dat_url, dat_path)

    # 2) 依翼形建立子資料夾，批次下載多組 Re 的 CSV
    out_folder = coeff_dir / af.replace("-il", "").upper()
    out_folder.mkdir(exist_ok=True)
    for re_val in RE_LIST:
        polar_id = f"xf-{af}-{re_val}{NCRIT_SUFFIX}"
        csv_url = f"http://airfoiltools.com/polar/csv?polar={polar_id}"
        csv_path = out_folder / f"{polar_id}.csv"
        try:
            urllib.request.urlretrieve(csv_url, csv_path)
            print(f"[OK] {csv_path}")
        except Exception as e:
            print(f"[FAIL] {polar_id}: {e}")
        time.sleep(0.5)  # 禮貌延遲避免被限流