from automatic import *


def follow():
    targets = []
    for p in (ROOT / "auto/-1").glob("*/choices.csv"):
        tab = pd.read_csv(p).query("arm=='B0' and mode=='adaptive' and reduced==True")
        if len(tab):
            row = tab.iloc[0]
            targets.extend((int(row.sc), int(row.rep), o) for o in range(10, 34))
    runjobs(trial_auto, targets)


if __name__ == "__main__":
    follow()
