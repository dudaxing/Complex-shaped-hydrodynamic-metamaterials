"""Join frozen R6 choices with segregated audits and verify their identities."""
import argparse
import json
from pathlib import Path

import numpy as np

from .grid_forecast import ORDER, digest, freeze, inputs
from .grid_holdout import HOLD, winners
from .grid_panel import NAMES, STEM, audit, keys, panel
from .grid_policy import METHODS, MESHES, decide
from .neighbor_fields import DATA, bind, mac_observation, norms
from .study_lattice_mfdco import REV, dump


def read(file):
    return json.loads(file.read_text(encoding="utf8"))


def fields(work, name, m):
    data, samples = [], []
    for j, layout in enumerate(panel(name)):
        path = work/f"audit_{name}_{m}_{j}.json"
        if not path.exists():
            raise FileNotFoundError(path)
        sample = audit((work, name, j, m))
        f, met = mac_observation(work, name.rsplit("_", 1)[0], *layout, m)
        np.testing.assert_allclose(met["L"], sample["metrics"]["L"], atol=1.e-13)
        data.append(f)
        samples.append(sample)
    return np.stack(data), samples


def collect(work):
    for name in NAMES:
        for suffix in ("_grid_choices", "_aligned_grid_choices", "_drift_choices"):
            if not (work/(name+suffix+".json")).is_file():
                raise ValueError("all M20 decisions must be locked before joining labels")
    old = read(DATA/(STEM+"_results.json"))["cases"]
    archive = read(DATA/(STEM+"_audit.json"))["cases"]
    cases, data, trials = {}, {}, {}
    with np.load(DATA/(STEM+"_audit.npz")) as base, np.load(DATA/(STEM+"_fields.npz")) as retained:
        for name in NAMES:
            c = old[name]
            rows = c["search"]["rows"]
            a = archive[name]
            kk = keys(name)
            assert len(set(kk)) == 7 and kk == [r["key"] for r in rows] == a["keys"]
            h0, goal = inputs(name)
            h = base[name+"_H"]
            np.testing.assert_array_equal(h[0], h0)
            assert all(len(r["trace"]) == (56, 40)[r["stage"]] for r in c["search"]["runs"])
            assert [r["seed"] for r in c["search"]["runs"]] == [0, 1, 2]*2
            for f, met in zip(h, a["M20"], strict=True):
                np.testing.assert_allclose(norms(f, goal)["L"], met["L"], atol=1.e-13)
            rec = dict(keys=kk, modes={}, drift=read(work/(name+"_drift_choices.json")),
                       validation={}, original=c["validation"]["selected"])
            for aligned, tag in ((True, "world"), (False, "local")):
                lock, z, diag = freeze(work, name, aligned)
                selection = read(work/(name+("_aligned" if aligned else "")+"_grid_choices.json"))
                assert selection["lock"] == lock
                for k in METHODS:
                    decision = selection["methods"][k]
                    j = decision["proposal"]
                    assert j == lock["proposals"][k] and decision["queries"] == [[20, 0], [20, j]]
                    check = decide(z, h0, goal, k, lambda i: h[i])
                    for f in ("proposal", "selected", "predicted", "updated", "scores"):
                        np.testing.assert_allclose(decision[f], check[f], atol=1.e-10)
                    assert decision["key"] == kk[decision["selected"]]
                assert selection["methods"]["legacy"]["selected"] == rec["original"]
                rec["modes"][tag] = dict(**selection, operators=diag if aligned else diag[1:])
                if aligned:
                    data[name+"_Z"] = z
                else:
                    data[name+"_local"] = z[1:]
            # Bind the actual cold- or warm-cache trials to their digests. Across
            # platforms a new M20 solve need not match the old audit byte for byte.
            paths = [*rec["modes"].values(), *rec["drift"].values()]
            for path in paths:
                for entry in path["methods"].values():
                    j = entry["proposal"]
                    tag = f"{name}_{j}"
                    if tag not in trials:
                        trials[tag] = mac_observation(work, name.rsplit("_", 1)[0], *panel(name)[j], 20)[0]
                        np.testing.assert_allclose(trials[tag], h[j], atol=1.e-10, rtol=1.e-7)
                    if digest(trials[tag]) != entry["trial_digest"]:
                        raise ValueError("unverified M20 trial")
            for m in MESHES[1:]:
                measured, samples = fields(work, name, m)
                np.testing.assert_allclose(measured[rec["original"]], retained[f"{name}_M{m}"],
                                           atol=1.e-10, rtol=1.e-7)
                data[f"{name}_H{m}"] = measured
                rec["validation"][m] = samples
            cases[name] = rec
            print("checked", name, flush=True)
    np.savez_compressed(DATA/"grid_responses.npz", **data)
    np.savez_compressed(DATA/"grid_trials.npz", **trials)
    dump(DATA/"grid_results.json", dict(V6=REV, order=ORDER, grids=MESHES, cases=cases))


def external(work):
    results = read(DATA/"grid_results.json")["cases"]
    answer, arrays = {}, {}
    for method in ("legacy", "robust"):
        for name, i in winners(work, method).items():
            selected = results[name]["modes"]["world"]["methods"][method]
            assert selected["selected"] == i
            if not (work/f"audit_{name}_{HOLD}_{i}.json").is_file():
                raise ValueError("missing independent validation")
            sample = audit((work, name, i, HOLD))
            f, met = mac_observation(work, name.rsplit("_", 1)[0], *panel(name)[i], HOLD)
            assert sample["key"] == selected["key"]
            np.testing.assert_allclose(met["L"], sample["metrics"]["L"], atol=1.e-13)
            arrays[f"{name}_{i}"] = f
            answer.setdefault(name, {})[method] = dict(index=i, **sample)
    np.savez_compressed(DATA/"grid_holdout.npz", **arrays)
    dump(DATA/"grid_holdout.json", dict(mesh=HOLD, count=len(arrays), cases=answer))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--step", choices=("panel", "holdout", "both"), default="both")
    args = p.parse_args()
    folder = args.work.resolve()
    bind(folder)
    if args.step != "holdout":
        collect(folder)
    if args.step != "panel":
        external(folder)
