"""校验并合并 corpus_*.csv，输出统一 schema"""
import csv, glob, os

FULL14 = ["w_over_h", "c_over_h", "angle_deg", "v_mps", "mu", "h_mm",
          "aspect", "mass_scale", "e_mm", "yaw_deg",
          "success", "jam", "escape", "y_out_mm"]
REQ = ["w_over_h", "c_over_h", "angle_deg", "v_mps", "mu",
       "h_mm", "e_mm", "yaw_deg", "success"]
OUT = "experiments/data/corpus_unified.csv"
FIELDS = FULL14 + ["src"]


def load(path):
    """返回 (rows, repaired) —— 自动修复 12 列表头 / 14 列数据"""
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.reader(f)
        header = next(rd)
        rows = list(rd)
    if rows and len(rows[0]) == 14 and len(header) == 12:
        header = list(FULL14)
        return [dict(zip(header, r)) for r in rows], True
    return [dict(zip(header, r)) for r in rows], False


def main():
    files = [f for f in sorted(glob.glob("experiments/data/corpus_*.csv"))
             if "unified" not in f]
    good = []
    for f in files:
        rows, rep = load(f)
        h = list(rows[0].keys()) if rows else []
        ok = all(k in h for k in REQ)
        print(f"{os.path.basename(f):22} {len(rows):7d} 行  修复={'是' if rep else '否'}  "
              f"必需列={'OK' if ok else 'MISSING'}")
        if ok:
            good.append((f, rows))
    n = 0
    with open(OUT, "w", newline="", encoding="utf-8") as fo:
        w = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for f, rows in good:
            for r in rows:
                try:
                    if float(r.get("success", "")) not in (0.0, 1.0):
                        continue
                except Exception:
                    continue
                r["src"] = os.path.basename(f)
                w.writerow(r)
                n += 1
    print(f"\n合并 {len(good)} 个文件，写出 {OUT}: {n} 行")


if __name__ == "__main__":
    main()
