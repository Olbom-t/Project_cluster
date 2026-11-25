from unittest.mock import patch
from study import *
import features12
import replay12


def main():
    checks = []
    for i, m, j in [(9, "hyper", 0), (10, "multi", 1)]:
        outputs = []

        def capture(section, tag, rows):
            if section == "B_choices":
                outputs.append(pd.DataFrame(rows).set_index("mode"))

        with (
            patch.object(features12, "save", capture),
            patch.object(replay12, "save", capture),
        ):
            features12.run(i, m, j)
            replay12.replay(i, m, j)
        left, right = outputs
        cols = ["s", "dim", "reduced", "alg", "k", "q", "c10", "geo", "ari_procedure"]
        pd.testing.assert_frame_equal(left[cols], right[cols], check_exact=True)
        checks.append(dict(file=f"{i:02}", model=m, rep=j, identical=True))
    save("controls", "replay_equivalence", checks)


if __name__ == "__main__":
    main()
