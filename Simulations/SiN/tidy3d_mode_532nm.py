"""Solve the modes of a straight oxide-clad SiN waveguide in Tidy3D."""

from pathlib import Path

import matplotlib.pyplot as plt
import tidy3d as td


# Edit these values for your cross-section. All lengths are in micrometers.
WAVELENGTH = 0.532
CORE_WIDTH = 0.60
CORE_THICKNESS = 0.20
OXIDE_ABOVE = 5.0  # measured from the top of the core to the metal
OXIDE_BELOW = 5.0  # measured from the bottom of the core to the silicon
METAL_MATERIAL = ("Al", "Rakic1995")  # model a continuous aluminum overlayer

# Numerical settings. The Si and metal extend into the absorbing boundaries.
SIDE_PADDING = 1.7  # on each side of the core
SILICON_DEPTH = 0.8  # modeled depth before truncating the bulk substrate
METAL_DEPTH = 0.3  # modeled depth before truncating the bulk metal
LATERAL_STEP = 0.020  # x mesh spacing; z uses the material-aware automatic grid
STEPS_PER_WAVELENGTH = 14
PML_CELLS = 12
TARGET_NEFF = 1.8
NUM_MODES = 2


def main():
    library = td.material_library
    nitride = library["Si3N4"]["Philipp1973Sellmeier"]
    oxide = library["FusedSilica"]["ZemaxPMLStable"]
    silicon = library["cSi"]["Green2008"]
    metal = library[METAL_MATERIAL[0]][METAL_MATERIAL[1]]

    # Propagation is along y. The mode solver uses the x-z cross-section at y=0.
    core_half_height = CORE_THICKNESS / 2
    silicon_top = -core_half_height - OXIDE_BELOW
    metal_bottom = core_half_height + OXIDE_ABOVE
    z_min = silicon_top - SILICON_DEPTH
    z_max = metal_bottom + METAL_DEPTH
    z_center = (z_min + z_max) / 2
    span_x = CORE_WIDTH + 2 * SIDE_PADDING
    span_z = z_max - z_min
    frequency = td.C_0 / WAVELENGTH

    structures = [
        td.Structure(
            name="Silicon substrate",
            geometry=td.Box(
                center=(0, 0, silicon_top - SILICON_DEPTH),
                size=(td.inf, td.inf, 2 * SILICON_DEPTH),
            ),
            medium=silicon,
        ),
        td.Structure(
            name="SiN core",
            geometry=td.Box(size=(CORE_WIDTH, td.inf, CORE_THICKNESS)),
            medium=nitride,
        ),
        td.Structure(
            name="Metal overlayer",
            geometry=td.Box(
                center=(0, 0, metal_bottom + METAL_DEPTH),
                size=(td.inf, td.inf, 2 * METAL_DEPTH),
            ),
            medium=metal,
        ),
    ]
    mode_sim = td.ModeSimulation(
        center=(0, 0, z_center),
        size=(span_x, 0, span_z),
        medium=oxide,
        structures=structures,
        grid_spec=td.GridSpec(
            wavelength=WAVELENGTH,
            grid_x=td.UniformGrid(dl=LATERAL_STEP),
            grid_z=td.AutoGrid(min_steps_per_wvl=STEPS_PER_WAVELENGTH),
        ),
        boundary_spec=td.BoundarySpec(
            x=td.Boundary.pec(), y=td.Boundary.periodic(), z=td.Boundary.pec()
        ),
        mode_spec=td.ModeSpec(
            num_modes=NUM_MODES,
            target_neff=TARGET_NEFF,
            num_pml=(PML_CELLS, PML_CELLS),
            precision="double",
        ),
        freqs=[frequency],
    )
    nx, _, nz = mode_sim.grid.num_cells
    print(f"Solving on a {nx} × {nz} cell cross-section.", flush=True)
    result = mode_sim.run_local()
    modes = result.modes
    print(modes.to_dataframe().to_string())

    figure, axes = plt.subplots(
        1, NUM_MODES + 1, figsize=(3 + 4 * NUM_MODES, 5), layout="constrained"
    )
    mode_sim.plot_mode_plane(ax=axes[0])
    axes[0].set_title("Waveguide stack")
    axes[0].text(0, (metal_bottom + z_max) / 2, METAL_MATERIAL[0], ha="center", va="center")
    axes[0].text(0, (silicon_top + z_min) / 2, "Si", ha="center", va="center")
    axes[0].text(0, metal_bottom / 2, r"SiO$_2$", ha="center")
    axes[0].text(0, silicon_top / 2, r"SiO$_2$", ha="center")

    for index, ax in enumerate(axes[1:]):
        result.plot_field("E", val="abs^2", mode_index=index, robust=False, ax=ax)
        n_eff = modes.n_eff.isel(f=0, mode_index=index).item()
        ax.set_title(f"Mode {index}, $n_{{eff}}$ = {n_eff:.4f}")
        x_zoom = min(span_x / 2, CORE_WIDTH / 2 + 0.8)
        z_zoom = core_half_height + 0.6
        ax.set_xlim(-x_zoom, x_zoom)
        ax.set_ylim(max(z_min, -z_zoom), min(z_max, z_zoom))

    figure.suptitle(f"SiN waveguide modes at {WAVELENGTH * 1000:g} nm")
    output = Path(f"sin_modes_{WAVELENGTH * 1000:g}nm.png")
    figure.savefig(output, dpi=180)
    print(f"Saved {output.resolve()}")
    plt.show()


if __name__ == "__main__":
    main()
