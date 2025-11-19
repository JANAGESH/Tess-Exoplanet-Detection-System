import os
import sys
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from astropy.io import fits
from astropy.table import Table
from astropy.stats import sigma_clip
from astropy.timeseries import BoxLeastSquares
import batman

# ==================================================
# CONFIGURATION
# ==================================================
FITS_DIR = "tess_fits"
OUT_DIR = "outputs"
ARR_DIR = os.path.join(OUT_DIR, "arrays")
IMG_DIR = os.path.join(OUT_DIR, "images", "fastfold")

os.makedirs(ARR_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)

MIN_PERIOD = 5.0 / 24.0  # 5 hours (days)
MAX_PERIOD = 15.0         # 15 days
MAX_FILES = 100           # number of FITS files to process
RNG = np.random.RandomState(42)

# ==================================================
# HELPER FUNCTIONS
# ==================================================
def read_tess_lc(fpath, prefer_pdcsap=True):
    with fits.open(fpath, memmap=True) as hdul:
        data = Table(hdul[1].data)
    time = np.array(data["TIME"], dtype=float)
    flux = np.array(
        data["PDCSAP_FLUX"] if prefer_pdcsap and "PDCSAP_FLUX" in data.colnames
        else data["SAP_FLUX"], dtype=float
    )
    mask = np.isfinite(time) & np.isfinite(flux)
    time, flux = time[mask], flux[mask]
    if len(time) == 0:
        return np.array([]), np.array([])
    flux /= np.nanmedian(flux)
    flux = sigma_clip(flux, sigma=5.0).filled(np.nanmedian(flux))
    return time, flux


def inject_transit(time, flux, period, rp_rs=0.03, a_rs=None, inc_deg=88.0):
    t0 = np.median(time)
    if a_rs is None:
        G = 6.67430e-11
        Msun, Rsun, day = 1.98847e30, 6.957e8, 86400
        a_meters = (G * Msun * (period * day) ** 2 / (4 * np.pi ** 2)) ** (1 / 3)
        a_rs = a_meters / Rsun
    params = batman.TransitParams()
    params.t0, params.per, params.rp, params.a, params.inc = t0, period, rp_rs, a_rs, inc_deg
    params.ecc, params.w = 0, 90
    params.limb_dark, params.u = "quadratic", [0.29, 0.34]
    model = batman.TransitModel(params, time).light_curve(params)
    return flux * model, model


def safe_bls(time, flux, min_period, max_period):
    mask = np.isfinite(time) & np.isfinite(flux)
    time, flux = np.array(time)[mask], np.array(flux)[mask]
    if len(time) < 5:
        return None
    durations = np.linspace(0.005, 0.3, 8)
    bls = BoxLeastSquares(time, flux)
    try:
        res = bls.autopower(durations, minimum_period=min_period, maximum_period=max_period)
    except Exception:
        return None
    best_idx = np.argmax(res.power)
    return {
        "best_period": float(res.period[best_idx]),
        "transit_time": float(res.transit_time[best_idx]),
        "depth": float(res.depth[best_idx]),
        "duration": float(res.duration[best_idx]),
        "power": float(res.power[best_idx]),
        "model_flux": bls.model(
            time,
            float(res.period[best_idx]),
            float(res.duration[best_idx]),
            float(res.transit_time[best_idx])
        ),
    }


def make_fast_fold_matrix(time, flux, delta_t):
    mask = np.isfinite(time) & np.isfinite(flux)
    time, flux = np.array(time)[mask], np.array(flux)[mask]
    if len(time) == 0:
        return np.zeros((1, 1))
    flux /= np.nanmedian(flux)
    tmin, tmax = np.nanmin(time), np.nanmax(time)
    n_steps = max(1, int((tmax - tmin) / delta_t))
    row_len = max(1, len(flux) // n_steps)
    flux = flux[: n_steps * row_len]
    return flux.reshape(n_steps, row_len)


def plot_fastfold_heatmap(base, matrix, outdir=IMG_DIR):
    safe_base = base.replace(".", "_")
    out_path = os.path.join(outdir, f"{safe_base}_fastfold.png")

    if os.path.exists(out_path):
        os.remove(out_path)

    plt.figure(figsize=(6, 4))
    plt.imshow(matrix, aspect="auto", cmap="magma", origin="lower")
    plt.colorbar(label="Flux")
    plt.title(f"{base} — Fast-Folded Heatmap")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path

# ==================================================
# MAIN
# ==================================================
def main():
    if not os.path.isdir(FITS_DIR):
        print(f"❌ Input folder '{FITS_DIR}' not found.")
        sys.exit(1)

    fits_files = sorted(
        [os.path.join(FITS_DIR, f) for f in os.listdir(FITS_DIR) if f.lower().endswith(".fits")]
    )[:MAX_FILES]

    print(f"Processing {len(fits_files)} FITS files...")
    summary = []

    for fpath in tqdm(fits_files, desc="Creating images and arrays..."):
        base = os.path.splitext(os.path.basename(fpath))[0]
        try:
            time, flux = read_tess_lc(fpath)
            if len(time) < 10:
                continue

            do_inject = RNG.rand() < 0.5
            if do_inject:
                inj_period = 10 ** RNG.uniform(math.log10(MIN_PERIOD), math.log10(MAX_PERIOD))
                flux_inj, inj_model = inject_transit(time, flux, inj_period)
                injected_flag = True
            else:
                inj_period = np.nan
                flux_inj, inj_model = flux.copy(), np.ones_like(flux)
                injected_flag = False

            bls_min = inj_period * 0.9 if injected_flag else MIN_PERIOD
            bls_max = inj_period * 1.1 if injected_flag else MAX_PERIOD
            bls_res = safe_bls(time, flux_inj, bls_min, bls_max)

            delta_t = inj_period if not np.isnan(inj_period) else 0.05
            matrix = make_fast_fold_matrix(time, flux_inj, delta_t=delta_t)

            npy_path = os.path.join(ARR_DIR, f"{base}_matrix.npy")
            if os.path.exists(npy_path):
                os.remove(npy_path)
            np.save(npy_path, matrix)

            img_path = plot_fastfold_heatmap(base, matrix)

            npz_path = os.path.join(ARR_DIR, f"{base}.npz")
            if os.path.exists(npz_path):
                os.remove(npz_path)
            np.savez_compressed(
                npz_path,
                time=time,
                flux=flux,
                flux_injected=flux_inj,
                inj_model=inj_model,
                bls_model=bls_res["model_flux"] if bls_res else np.array([]),
            )

            flux_std = float(np.nanstd(flux_inj))
            snr = (1 - np.nanmin(inj_model)) / flux_std if injected_flag and flux_std > 0 else np.nan

            summary.append({
                "file": base,
                "status": "Injected" if injected_flag else "Uninjected",
                "inj_period_days": inj_period if injected_flag else np.nan,
                "folded_period_days": bls_res["best_period"] if bls_res else np.nan,
                "depth": bls_res["depth"] if bls_res else np.nan,
                "duration": bls_res["duration"] if bls_res else np.nan,
                "bls_power": bls_res["power"] if bls_res else np.nan,
                "flux_std": flux_std,
                "snr": snr,
                "array_npy": npy_path,
                "array_npz": npz_path,
                "heatmap_img": img_path,
            })

        except Exception as e:
            print(f"⚠️ Error with {base}: {e}")
            continue

    df = pd.DataFrame(summary)
    csv_path = os.path.join(OUT_DIR, "dataset_summary.csv")

    # overwrite CSV
    if os.path.exists(csv_path):
        os.remove(csv_path)

    df.to_csv(csv_path, index=False)

    print("\n✅ Done! Saved arrays & heatmaps to:", OUT_DIR)
    print("✅ Summary CSV:", csv_path)
    print("✅ Fast-Folded heatmaps saved in:", IMG_DIR)


if __name__ == "__main__":
    main()