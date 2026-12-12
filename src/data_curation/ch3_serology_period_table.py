"""Build the chapter 3 reader table from the independently extracted period counts."""
import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
INPUT = Path(__file__).resolve().parents[3] / "shared/results/serology_denovo_primary_contrasts.csv"
OUTPUT = RESULTS / "ch3_serology_period_table.csv"


def period(row, side):
    n = int(row[f"{side}_n"])
    events = int(row[f"{side}_events"])
    assert 0 <= events <= n
    lower = float(row[f"{side}_low95"])
    upper = float(row[f"{side}_high95"])
    return f"{events}/{n}，{100 * events / n:.2f}（{lower:.2f}～{upper:.2f}）"


def main():
    columns = ["地区及年龄（岁）", "前期", "前期阳性数/受检数，%（95% CI）",
               "后期", "后期阳性数/受检数，%（95% CI）", "后期减前期，百分点（95% CI）"]
    with INPUT.open(encoding="utf-8") as src, OUTPUT.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns)
        for row in csv.DictReader(src):
            assert row["analyte"] == "anti-PT IgG" and row["cutoff"] == "≥100" and row["unit"] == "IU/mL"
            delta, lo, hi = [float(row[k]) for k in ("difference_pp", "diff_low95", "diff_high95")]
            difference = f"{delta:.2f}（{lo:.2f}～{hi:.2f}）".replace("-", "−")
            writer.writerow([f'{row["location"]}，{row["age_years"]}', row["first_period"], period(row, "first"),
                             row["second_period"], period(row, "second"), difference])


if __name__ == "__main__":
    main()
