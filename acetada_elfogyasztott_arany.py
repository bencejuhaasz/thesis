import argparse
from pathlib import Path

import numpy as np

import benchmark as bm
import prereg_tests as P

HERE = Path(__file__).resolve().parent
RUN = "final_acetada_lite_macros"

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", required=True)
bm.DATA_DIR = Path(ap.parse_args().data_dir)

cfg = bm.DATASETS["acetada"]
_, _, out = bm.call_loader("acetada", cfg)
meals = bm.pick_frame("acetada", cfg, out).query(cfg["query"])
meals = meals.set_index(meals["before_filepath"].astype(str))

tested = P.load_run(RUN, HERE / "results")[0]
tested.index = tested.index.astype(str)
m = meals.loc[tested.index]
print(f"tested meals {len(tested)}, matched {len(m)}")

same = np.isclose(m["consumed_g"], tested["t_mass_g"], rtol=1e-6, atol=1e-6)
print(f"reference mass = consumed_g: {int(same.sum())}/{len(m)}")

f = m["consumed_g"] / m["served_g"]
print(f"consumed / served, sum over meals: {100 * m['consumed_g'].sum() / m['served_g'].sum():.1f}%")
print(f"consumed / served per meal: mean {100 * f.mean():.1f}%, median {100 * f.median():.1f}%")
print(f"meals with leftovers (consumed < served): {int((f < 1 - 1e-9).sum())}/{len(m)}")
