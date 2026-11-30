from pathlib import Path

import numpy as np

import benchmark as bm
import prereg_tests as P

HERE = Path(__file__).resolve().parent
RUN = "final_acetada_lite_macros"

cfg = bm.DATASETS["acetada"]
_, _, out = bm.call_loader("acetada", cfg)
meals = bm.pick_frame("acetada", cfg, out).query(cfg["query"])
meals = meals.set_index(meals["before_filepath"].astype(str))

tested = P.load_run(RUN, HERE / "results")[0]
tested.index = tested.index.astype(str)
missing = tested.index.difference(meals.index)
m = meals.loc[meals.index.isin(tested.index)]
m = m[~m.index.duplicated()]
print(f"tested meals {len(tested)}, matched {len(m)}, not found {len(missing)}")

same = np.isclose(m["consumed_g"], tested.loc[m.index, "t_mass_g"], rtol=1e-6, atol=1e-6)
print(f"reference mass = consumed_g: {int(same.sum())}/{len(m)}")

v = m[(m["served_g"] > 0) & m["consumed_g"].notna()]
f = v["consumed_g"] / v["served_g"]
print(f"meals with served_g > 0: {len(v)}")
print(f"consumed / served, sum over meals: {100 * v['consumed_g'].sum() / v['served_g'].sum():.1f}%")
print(f"consumed / served per meal: mean {100 * f.mean():.1f}%, median {100 * f.median():.1f}%")
print(f"meals with leftovers (consumed < served): {int((f < 1 - 1e-9).sum())}/{len(v)}")
