"""Build the H0/H1 spectrum-sensing dataset from RadioML or from the synthetic generator.

Examples
    python -I experiments/00_prepare_data.py --source radioml --path data/raw/RML2016.10a.tar.bz2
    python -I experiments/00_prepare_data.py --source synthetic --channel rayleigh --name synth_rayleigh
Output
    data/processed/<name>.npz         x, y, snr, mod, train/val/test indices, mod_names
    data/processed/<name>_info.json   diagnostics (noise powers, energy CV, noise PSD flatness)
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np

from adeco.data import radioml, synthetic
from adeco.utils import PROC_DIR, ROOT, ensure_dirs, save_json, timer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["radioml", "synthetic"], required=True)
    ap.add_argument("--path", default="data/raw/RML2016.10a.tar.bz2")
    ap.add_argument("--name", default=None)
    ap.add_argument("--channel", default="rayleigh", choices=["awgn", "rayleigh", "multipath"])
    ap.add_argument("--n-per", type=int, default=1000, help="synthetic vectors per (mod, SNR)")
    ap.add_argument("--noise-unc-db", type=float, default=0.0)
    ap.add_argument("--color-h0", choices=["auto", "yes", "no"], default="auto")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    ensure_dirs(PROC_DIR)

    with timer("load"):
        if a.source == "radioml":
            p = pathlib.Path(a.path)
            if not p.is_absolute():
                p = ROOT / p
            d = radioml.read_radioml_dict(p)
            name = a.name or p.name.split(".tar")[0].replace(".pkl", "").replace(".dat", "")
        else:
            d = synthetic.generate(n_per=a.n_per, channel=a.channel, seed=a.seed)
            name = a.name or f"synth_{a.channel}"
        X, mod, snr, mod_names = radioml.dict_to_arrays(d)
        del d
    print(f"{name}: {X.shape[0]} vectors, {len(mod_names)} modulations {mod_names}, "
          f"SNR {snr.min()}..{snr.max()} dB")

    diag = radioml.energy_diagnostics(X, snr)
    flat = diag["lowest_snr_psd_flatness"]
    colour = a.color_h0 == "yes" or (a.color_h0 == "auto" and flat < 0.9)
    print(f"lowest-SNR energy CV per SNR: {diag['per_snr'][int(snr.min())]['energy_cv']:.4f} "
          f"(Gaussian expectation {1/np.sqrt(diag['L']):.4f}); noise PSD flatness {flat:.3f}"
          f" -> colour H0: {colour}")
    h0_psd = np.array(diag["lowest_snr_psd"]) if colour else None

    with timer("build H0/H1"):
        ds = radioml.build_sensing_dataset(X, mod, snr, seed=a.seed,
                                           noise_uncertainty_db=a.noise_unc_db, h0_psd=h0_psd)
    tr, va, te = radioml.stratified_split(ds["y"], ds["snr"], ds["mod"], seed=a.seed)
    print(f"L1-normalised input: {ds['info']['l1_normalised_input']} (CV of the L1 norm {ds['info']['l1_norm_cv']:.1e}); "
          f"energy leak fix applied: {ds['info']['energy_leak_fix_applied']}; split train/val/test = {len(tr)}/{len(va)}/{len(te)}")
    hi = ds["info"]
    if hi.get("h0_model") == "donor":
        print(f"H0 = noise surrogates of the {hi['h0_donor_snr_db']} dB vectors of the same split "
              f"(donors train/val/test {[v['donors'] for v in hi['h0_donor_counts'].values()]}); "
              f"repeat rate lag 1 {hi['repeat_rate_lag1']:.4f}, lag 2 {hi['repeat_rate_lag2']:.4f}")
    with timer("leak check"):
        s0 = int(snr.min())
        checks = [radioml.leak_check(ds["x"], ds["y"], ds["snr"], s, split=(tr, te)) for s in (s0, s0 + 2, s0 + 6)]
    for c in checks:
        print(f"leak check at {c['snr']} dB: AUC from scale/shape statistics {c['auc_nuisance_features']:.3f}, "
              f"from the energy alone {c['auc_energy']:.3f} (equal values = no leak)")
    if a.source == "radioml" and ds["info"]["l1_normalised_input"]:
        # the same check for the H0 models that are NOT used, to document the leaks that the chosen model removes
        for variant, kw in (("white Gaussian H0, no L1 processing (not used)", {"l1_matched": False}),
                            ("white Gaussian H0 with L1 processing (not used)", {"h0_model": "gaussian"})):
            alt = radioml.build_sensing_dataset(X, mod, snr, seed=a.seed, **kw)
            c = radioml.leak_check(alt["x"], alt["y"], alt["snr"], int(snr.min()), split=(tr, te))
            print(f"  {variant}: AUC {c['auc_nuisance_features']:.3f} vs energy {c['auc_energy']:.3f}")
            checks.append({**c, "variant": variant})
            del alt
    ds["info"]["leak_check"] = checks

    out = PROC_DIR / f"{name}.npz"
    with timer("save"):
        np.savez(out, x=ds["x"], y=ds["y"], snr=ds["snr"], mod=ds["mod"], train=tr, val=va, test=te,
                 mod_names=np.array(mod_names))
    save_json({"source": a.source, "args": vars(a), "diagnostics": diag, "build_info": ds["info"]},
              PROC_DIR / f"{name}_info.json")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
