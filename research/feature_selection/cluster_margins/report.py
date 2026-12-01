from experiment import HERE, AREA, IDS, pd
from publish_cm import read


def num(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def main():
    n = read(HERE / "tables/Кандидаты.csv")
    arch = read(AREA / "exhaustive_a/comparison.csv").set_index("id")
    rows = []
    for i in IDS:
        tab = n[n.id == i]
        base = tab[tab.method == "full"].iloc[0]
        cand = tab[tab.method.str.contains("CM1")].sort_values(["q", "dim"]).iloc[0]
        rows.append(
            f"| {i} | {arch.loc[i, 'campaign']} | {int(base.n)} | {int(base.dim)} | {int(cand.dim)} | {num(100 * base.q)} → {num(100 * cand.q)} | {num(100 * cand.c10, 1)} | {int(cand.lost)} |"
        )
    text = (
        (HERE / "report_template.md").read_text().replace("TABLE_ROWS", "\n".join(rows))
    )
    (HERE / "REPORT.md").write_text(text)


if __name__ == "__main__":
    main()
