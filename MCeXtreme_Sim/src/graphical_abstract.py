"""Generate the graphical abstract using the existing MCX tissue model.
Place this file in MCeXtreme_Sim/src and run it with the project's environment.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pmcx

import tissue_model.tissue_params as params
import photon_sim.monte_carlo as mc

# User-configurable settings
WAVELENGTH_NM = 1040
RING_NUMBER = 1                  # 1 -> 1.7 mm in the current model
NPHOTON = 10_000_000             # Increase to 100_000_000 for smoother replay
FONT_SIZE = 18
PLOT_HALF_WIDTH_MM = 5.0         # Display crop only; simulation volume unchanged
PLOT_DEPTH_MM = 5.0              # Set to None to display the full model depth
LOG_MIN = -6                    # Each map normalized to its own slice maximum
OUTPUT = Path(__file__).resolve().with_name("graphical_abstract.pdf")
SHOW_PLOT = True


def optical_properties(wavelength):
    """Use the same wavelength-dependent properties as sim_gen.py."""
    prop = [
        mc.background_optic_params,
        [params.glass_mu_a_sim, params.glass_mu_s_sim,
         params.glass_g_sim, params.glass_n_sim],
    ]
    for layer in ("epi", "derm", "sub"):
        prop.append([
            float(getattr(params, f"{layer}_mu_a_sim").loc[wavelength]),
            float(getattr(params, f"{layer}_mu_s_sim").loc[wavelength]),
            float(getattr(params, f"{layer}_g_sim").loc[wavelength]),
            float(getattr(params, f"{layer}_n_sim")),
        ])
    return prop


def time_integrated_map(array):
    array = np.asarray(array)
    if array.ndim == 4:
        return array.sum(axis=3)
    if array.ndim == 3:
        return array
    raise ValueError(f"Unexpected MCX volume shape: {array.shape}")


def select_seed_columns(seeds, mask):
    """MCX normally stores one seed per column; support row-oriented output too."""
    seeds = np.asarray(seeds)
    if seeds.ndim != 2:
        raise ValueError(f"Unexpected seed array shape: {seeds.shape}")
    if seeds.shape[1] == mask.size:
        return np.asfortranarray(seeds[:, mask])
    if seeds.shape[0] == mask.size:
        return np.asfortranarray(seeds[mask, :].T)
    raise ValueError("Number of photon seeds does not match detected photons.")


def simulate(wavelength, ring_number, photon_count):
    if ring_number not in range(1, 6):
        raise ValueError("RING_NUMBER must be 1 through 5.")
    sds = getattr(params, f"SDS_{ring_number}_mm")
    inner = getattr(params, f"ring_{ring_number}_inner_rad")
    outer = getattr(params, f"ring_{ring_number}_outer_rad")
    # Same volume, geometry and time window as run_simulation().
    # Enable volume/seed outputs, which the production sweep disables.
    cfg = {
        "nphoton": int(photon_count),
        "vol": mc.vol,
        "prop": optical_properties(wavelength),
        "srcpos": [params.src_x_vox, params.src_y_vox, params.src_z_vox],
        "srcdir": [0, 0, 1],
        "detpos": [[params.det_x_vox, params.det_y_vox,
                    params.det_z_vox, params.det_r_vox]],
        "tstart": 0,
        "tend": 10e-9,
        "tstep": 10e-9,
        "unitinmm": params.vox_size_mm,
        "autopilot": 1,
        "gpuid": 1,
        "issrcfrom0": 1,
        "issavedet": 1,
        "issaveseed": 1,
        "issave2pt": 1,
        "maxdetphoton": int(photon_count),
        "seed": -1,
        "savedetflag": "dspx",
        "outputtype": "fluence",
    }
    forward = pmcx.mcxlab(cfg)
    detp = forward["detp"]
    positions = np.asarray(detp["p"]) * params.vox_size_mm
    radius = np.hypot(positions[:, 0] - params.src_x_mm,
                      positions[:, 1] - params.src_y_mm)
    mask = (radius >= inner) & (radius <= outer)
    if not np.any(mask):
        raise RuntimeError("No photons detected in selected ring. Increase NPHOTON.")
    print(f"{wavelength} nm, SDS {sds:g} mm: {mask.sum():,} detected photons in ring")

    # Replay only the selected ring's detected photons, maintaining their seeds.
    raw = np.asarray(detp["data"])
    if raw.ndim != 2 or raw.shape[1] != mask.size:
        raise ValueError(f"Unexpected raw detected-photon array: {raw.shape}")
    replay_cfg = cfg.copy()
    replay_cfg.update({
        "outputtype": "jacobian",
        "detphotons": np.asfortranarray(raw[:, mask]),
        "seed": select_seed_columns(forward["seeds"], mask),
        "replaydet": 1,
        "issave2pt": 1,
        "issaveseed": 0,
        "issavedet": 0,
        "isnormalized": 0,
    })
    replay = pmcx.run(replay_cfg)
    fluence = time_integrated_map(forward["flux"])
    jacobian = time_integrated_map(replay["flux"])

    # The relative tissue pathlength fractions use the same definition as
    # run_simulation(), rather than including the glass in the denominator.
    weights = np.asarray(pmcx.detweight(detp)).reshape(-1)[mask]
    paths = np.asarray(detp["ppath"])[mask, 1:4] * params.vox_size_mm
    weighted_paths = (weights[:, None] * paths).sum(axis=0)
    fractions = 100 * weighted_paths / weighted_paths.sum()
    for name, fraction in zip(("Epidermis", "Dermis", "Subcutaneous"), fractions):
        print(f"{name} relative pathlength: {fraction:.2f}%")
    return fluence, jacobian, sds


def relative_log_slice(volume, y_index):
    # Plot magnitude, not signed Jacobian; normalize independently per panel.
    data = np.abs(volume[:, y_index, :].T)
    peak = np.max(data)
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError("Cannot normalize an empty/nonfinite MCX map.")
    return np.log10(np.maximum(data / peak, 10.0 ** LOG_MIN))


def plot_maps(fluence, jacobian, wavelength, sds):
    unit = params.vox_size_mm
    y_index = int(params.src_y_vox)
    x0 = -params.src_x_mm
    x1 = mc.vol.shape[0] * unit - params.src_x_mm
    depth = mc.vol.shape[2] * unit
    bottom = depth if PLOT_DEPTH_MM is None else min(PLOT_DEPTH_MM, depth)
    half_width = PLOT_HALF_WIDTH_MM
    glass = params.bot_glass_depth_vox * unit
    epi = params.bot_epi_depth_vox * unit
    derm = params.bot_derm_depth_vox * unit

    with plt.rc_context({"font.size": FONT_SIZE, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(13, 6.4),
                                 sharex=True, sharey=True, layout="constrained")
        fig.suptitle(f"{wavelength} nm | SDS = {sds:g} mm", fontsize=FONT_SIZE)
        for ax, volume, title in zip(
                axes, (fluence, jacobian),
                ("Fluence Map", "Spatial Absorption Sensitivity")):
            im = ax.imshow(relative_log_slice(volume, y_index),
                           extent=[x0, x1, depth, 0], origin="upper",
                           cmap="viridis", vmin=LOG_MIN, vmax=0,
                           interpolation="nearest", aspect="equal")
            ax.set_title(title, fontsize=FONT_SIZE)
            ax.set_xlabel("Lateral distance (mm)", fontsize=FONT_SIZE)
            ax.set_xlim(-half_width, half_width)
            ax.set_ylim(bottom, -0.25)
            ax.tick_params(labelsize=FONT_SIZE)
            for boundary in (glass, epi, derm):
                ax.axhline(boundary, color="black", linestyle="--", linewidth=1.1)
            # The ring intersects the central x-z plane on both sides of source.
            ax.plot(0, 0, marker="v", color="red", markersize=10, clip_on=False)
            ax.plot([-sds, sds], [0, 0], linestyle="none", marker="v",
                    color="deepskyblue", markeredgecolor="navy", markersize=10,
                    clip_on=False)
        axes[0].set_ylabel("Depth (mm)", fontsize=FONT_SIZE)
        # Label thin epidermis by a leader rather than exaggerating its thickness.
        label_x = -0.94 * half_width
        axes[0].annotate("Epidermis", xy=(label_x + 0.6, (glass + epi) / 2),
                         xytext=(label_x, 1.85), fontsize=FONT_SIZE,
                         color="white", va="center",
                         arrowprops={"arrowstyle": "->", "color": "white", "lw": 1.3},
                         bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none"})
        axes[0].text(label_x, (epi + derm) / 2, "Dermis", color="white",
                     fontsize=FONT_SIZE, va="center",
                     bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none"})
        axes[0].text(label_x, min(3.1, bottom - 0.4), "Subcutaneous", color="white",
                     fontsize=FONT_SIZE, va="center",
                     bbox={"facecolor": "black", "alpha": 0.6, "edgecolor": "none"})
        handles = [
            Line2D([], [], marker="v", linestyle="none", color="red", label="Source"),
            Line2D([], [], marker="v", linestyle="none", color="deepskyblue",
                   markeredgecolor="navy", label="Detector ring"),
        ]
        axes[1].legend(handles=handles, loc="lower right", fontsize=FONT_SIZE)
        cb = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.025)
        cb.set_label(r"$\log_{10}$(relative magnitude)", fontsize=FONT_SIZE)
        cb.ax.tick_params(labelsize=FONT_SIZE)
        fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
        print(f"Saved: {OUTPUT}")
        if SHOW_PLOT:
            plt.show()
        else:
            plt.close(fig)


def main():
    fluence, jacobian, sds = simulate(WAVELENGTH_NM, RING_NUMBER, NPHOTON)
    plot_maps(fluence, jacobian, WAVELENGTH_NM, sds)


if __name__ == "__main__":
    main()
