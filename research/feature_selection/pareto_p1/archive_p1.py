"""Use the published S1-D pipeline with P1-D comparison and a separate output folder."""

import sys
import numpy as np
import pandas as pd
from rule import HERE, P1Space, S1
from importlib.util import module_from_spec, spec_from_file_location

spec = spec_from_file_location("p1_s1_runner", S1 / "real.py")
s1_pipeline = module_from_spec(spec)
spec.loader.exec_module(s1_pipeline)


def run(dataset_ids):
    for dataset_id in dataset_ids:
        directory = HERE / "results" / str(dataset_id)
        directory.mkdir(parents=True, exist_ok=True)

        def load(tag_id, tag):
            draw = original_draw(tag_id, tag)
            if tag == "native":
                state["draw"] = draw
            return draw

        class RecordedSpace(P1Space):
            def __init__(self, F, mult):
                super().__init__(F, mult)
                d = state.pop("draw", None)
                if d is None:
                    return
                rows = []
                all_rows = np.arange(len(F))
                for ix in self.islands:
                    outside = np.setdiff1d(all_rows, ix, assume_unique=True)
                    rows.append(
                        dict(
                            component=int(ix[0]),
                            size=len(ix),
                            diameter=F[np.ix_(ix, ix)].max(),
                            nearest_external=F[np.ix_(ix, outside)].min(),
                            source_lines="|".join(map(str, d.f.source_line.iloc[ix])),
                            uiks="|".join(map(str, d.f.uik.iloc[ix])),
                        )
                    )
                pd.DataFrame(rows).to_csv(directory / "components.csv", index=False)

        state = {}
        original_draw = s1_pipeline.Draw
        original_space = s1_pipeline.Space
        try:
            s1_pipeline.Space = RecordedSpace
            s1_pipeline.Draw = load
            s1_pipeline.OUT = HERE / "results"
            s1_pipeline.run(dataset_id)
        finally:
            s1_pipeline.Draw = original_draw
            s1_pipeline.Space = original_space
        print(dataset_id, "complete", flush=True)


if __name__ == "__main__":
    run([int(arg) for arg in sys.argv[1:]] or s1_pipeline.IDS)
