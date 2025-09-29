import click
import MDAnalysis as mda
import mdtraj as mdt
import numpy as np
import os  # OS allows you to interact with the operating system (standard Py library)
import pandas as pd
import sys  # Similar to OS

from openpyxl import (
    Workbook,
)  # A library that has the ability to create and interact with Excel files (openpyxl = open-source Python Excel)
from pathlib import (
    Path,
)  # A standard library for Path strings with various linux commands embedded within (i.e. iterdir, cwd, glob, ...)

sys.path.append(
    str(Path.cwd())
)  # We are telling it to set "HOME" directory to (~/MMH_Analysis_Package/src) instead of e.g. media/mmh/...
# This is so that we can import local modules more generically
# Including all of the imports below
import mdevaluate as mde  # This is our revised version located at ~/MMH_Analysis_Package/src/mdevaluate (in this folder)
from functions import mdevaluate_analysis, mdtraj_analysis
from utils.coordinates import (
    centers_of_masses,
    vectorize_residue,
    filter_by_z,
    Selectors,
)
from utils.plotting import plot_heatmap, plot_line
from functions import mdanalysis_analysis as hbonds
from utils.logging import log_analysis_yaml
from functools import partial


@click.group()
def cli():
    """Main CLI entry point."""
    pass


@click.command()
@click.option(
    "-i",
    "--input",
    "sim_dir",
    help="Path to simulation directory containing trajectory and topology files. This directory will also be used to dump output files unless otherwise specified.",
)
@click.option(
    "-o",
    "--output",
    "out_dir",
    help="Path to dump output files from analysis.",
    default=None,
)
@click.option(
    "-tr",
    "--trajectory",
    "trajectory",
    help="Name of the trajectory file located within -d / --directory.",
)
@click.option(
    "-tp",
    "--topology",
    "topology",
    help="Name of the topology file located within -d / --directory.",
)
@click.option(
    "-st",
    "--structure",
    "structure",
    help="Name of the structure (i.e. .gro) file located within -d / --directory.",
)
@click.option(
    "-r",
    "--resname",
    "res_name",
    help="Name of the residue to be analyzed.",
    default=None,
)
@click.option(
    "-a",
    "--atoms",
    "atoms",
    nargs=2,  # Allows us to use 1 argument for both inputs rather than 2 individual arguments. Ex: -a O01 C0O
    help="Two atoms for analysis located on the residue specified in -res / --resname.",
    default=None,
)
@click.option(
    "-s",
    "--segments",
    "num_segments",
    help="Number of starting points to use with correlation functions.",
    type=click.IntRange(
        10, 1000, clamp=True
    ),  # IntRange does a check on the user input to verify 1) it is an int in range (n, m)
    # and 2) if you go over the range, clamp=True will round it up to n or down to m
    default=500,
)
@click.option(
    "-d",
    "--diameter",
    "pore_diameter",
    help="Diameter of the pore in nm.",
    type=click.FloatRange(
        0, 1000, clamp=False
    ),  # FloatRange is the same as IntRange, but allows decimal values.
    default=None,
)
@click.option(
    "-q",
    "--q",
    "q_val",
    type=float,
    help="Magnitude of the scattering vector, q.",
    default=None,
)
@click.option(
    "-ov",  # Abbreviated terminal input
    "--override",  # Extended terminal input
    "override",  # Abbreviated/extended terminal input -> Terminal output
    help="Force re-run of calculations.",
    is_flag=True,  # A flag is only True when present in the command line input (default = False)
)
@click.option(
    "-po",
    "--plot",
    "plot_only",
    help="Skip calculations and regenerate plots of existing data.",
    is_flag=True,
)
def Run(
    sim_dir: Path,
    out_dir: Path,
    trajectory: str,
    topology: str,
    structure: str,
    res_name: str,
    atoms: list[str],
    num_segments: int,
    pore_diameter: float,
    q_val: float,
    override: bool,  # Terminal output -> Function input
    plot_only: bool,
):
    """MDEvaluate coordinates"""
    mde_coords = mde.open(
        directory=sim_dir, topology=topology, trajectory=trajectory, nojump=True
    )
    mde_vectors = vectorize_residue(
        mde_coords=mde_coords, res_name=res_name, atoms=atoms
    )
    mde_com = centers_of_masses(mde_coords=mde_coords, res_name=res_name)
    mde_atom_1_coords = mde_coords.subset(atom_name=atoms[0], residue_name=res_name)
    mde_atom_2_coords = mde_coords.subset(atom_name=atoms[1], residue_name=res_name)

    if True is True:
        pore_filter = np.where(
            (mde_coords[-1].atom_names == "Si") | (mde_coords[-1].atom_names == "Os")
        )
        pore_coords = mde_coords[-1][pore_filter]

        # --- Boundaries
        system_upper = np.max(mde_coords[-1][:, 2])

        pore_lower = np.min(pore_coords[:, 2]) + 0.2
        pore_upper = np.max(pore_coords[:, 2]) - 0.2

        if system_upper - pore_upper - 1.5 < 1.0:
            raise ValueError("Not enough space in reservoir to do a reliable analysis.")

        # --- Selectors
        pore_selector = Selectors("axial", lower=pore_lower, upper=pore_upper)
        res_selector = Selectors(
            "axial", lower=pore_upper + 1.0, upper=system_upper - 0.5
        )

        selectors_list = [("pore", pore_selector), ("reservoir", res_selector)]

    elif True is False:
        pass

    dir_out = (
        os.path.join(out_dir, "Analysis", f"{res_name}")
        if out_dir is not None
        else os.path.join(sim_dir, "Analysis", f"{res_name}")
    )

    # MDAnalysis coordinates
    # mda_coords = mda.Universe(
    #     os.path.join(sim_dir, topology), os.path.join(sim_dir, trajectory)
    # )
    # # MDTrajectory coordinates
    # mdt_coords = mdt.load(
    #     os.path.join(sim_dir, trajectory), top=os.path.join(sim_dir, structure)
    # )

    # mdt_resid_idxs = mdt_coords.topology.select(f"resname {res_name}") # Fetch the indices for residues matching resname
    # mdt_resid_traj = mdt_coords.atom_slice(mdt_resid_idxs) # Filter the mdtrajectory coordinates to only have the residue of interest

    # # Define output directories
    # dir_out = (
    #     os.path.join(out_dir, "Analysis", f"{res_name}")
    #     if out_dir is not None
    #     else os.path.join(sim_dir, "Analysis", f"{res_name}")
    # )

    # os.makedirs(dir_out, exist_ok=True)

    yaml_out = Path(os.path.join(dir_out, f"log_{atoms[0]}_{atoms[1]}.yaml"))
    # xlsx_out = Path(
    #     os.path.join(dir_out, f"results_{res_name}_{atoms[0]}_{atoms[1]}.xlsx")
    # )

    params = {
        "sim_directory": sim_dir,
        "trajectory": trajectory,
        "topology": topology,
        "res_name": res_name,
        "atoms": atoms,
        "num_segments": num_segments,
        "pore_diameter": pore_diameter,
        "q_magnitude": q_val,
    }

    # if not os.path.exists(xlsx_out):
    #     wb = Workbook() # wb = workbook
    #     ws = wb["Sheet"] # ws = worksheet
    #     ws.title = "Parameters" # Rename the first sheet to Parameters
    #     ws.cell(
    #         row=1,
    #         column=1,
    #         value="Check summary.yaml for more accurate parameters as those listed here are for the initial analysis only (i.e., not necessarily for regenerated analyses.)",
    #     ) # ws.cell allows you to update the value in a worksheet's cell. row = row[1:infinity], column = column[1:infinity], value = whatever you want to put in the cell
    #     for i, (param, value) in enumerate(params.items(), start=2):
    #         ws.cell(row=i, column=1, value=param)
    #         ws.cell(row=i, column=2, value=str(value))
    #     wb.save(xlsx_out)

    for label, selector in selectors_list:
        selector_out = os.path.join(dir_out, label)

        # ============================================
        # =====     Center of Mass Analyses      =====
        # ============================================
        com_analysis = mdevaluate_analysis.Run_Analysis(
            coords=mde_com, selector=selector, segments=num_segments
        )
        # ===== Mean square displacement =====
        os.makedirs(os.path.join(selector_out, "MSD"), exist_ok=True)
        for axis in ["all"]:
            csv_out = os.path.join(selector_out, "MSD", f"MSD_{axis}.csv")
            png_out = os.path.join(selector_out, "MSD", f"MSD_{axis}.png")

            if override or not os.path.exists(csv_out):
                print(f"Calculating {label} {axis} MSD...")
                function = partial(mde.correlation.msd, axis=axis)
                df = com_analysis.shifted_correlation(function)
                df.to_csv(csv_out, index=False)
                log_analysis_yaml(
                    log_path=yaml_out,
                    analysis_name=f"MSD {axis}",
                    file_path=csv_out,
                    parameters=params,
                )
            else:
                df = pd.read_csv(csv_out)

            if plot_only or not os.path.exists(png_out):
                plot_line(
                    output_path=png_out,
                    x_data=df.iloc[:, 0],
                    y_data=df.drop(df.columns[0], axis=1),
                    x_axis_scale="log",
                    x_axis_label=r"$\mathbf{\mathit{t}}$ / ps",
                    y_axis_scale="log",
                    y_axis_label=r"<r$^2$> / nm$^2$$\cdot$ps$^{-1}$",
                )

        # ===== Incoherent Scattering Function =====
        os.makedirs(os.path.join(selector_out, "ISF"), exist_ok=True)
        for axis in ["all"]:
            csv_out = os.path.join(selector_out, "ISF", f"ISF_{axis}.csv")
            png_out = os.path.join(selector_out, "ISF", f"ISF_{axis}.png")

            if override or not os.path.exists(csv_out):
                print(f"Calculating {label} {axis} ISF...")
                print("[WARNING] make sure to put q value calculation back in")
                function = partial(mde.correlation.isf, q=12.6, axis=axis)
                df = com_analysis.shifted_correlation(function)
                df.to_csv(csv_out, index=False)
                log_analysis_yaml(
                    log_path=yaml_out,
                    analysis_name=f"ISF {axis}",
                    file_path=csv_out,
                    parameters=params,
                )
            else:
                df = pd.read_csv(csv_out)

            if plot_only or not os.path.exists(png_out):
                plot_line(
                    output_path=png_out,
                    x_data=df.iloc[:, 0],
                    y_data=df.drop(df.columns[0], axis=1),
                    x_axis_scale="log",
                    x_axis_label="t / ps",
                    y_axis_label=f"ISF(q={q_val:.1f}, t)",
                )

        # ===== Non-Gaussian Parameter =====
        os.makedirs(os.path.join(selector_out, "Etc"), exist_ok=True)
        csv_out = os.path.join(selector_out, "Etc", "non_gauss.csv")
        png_out = os.path.join(selector_out, "Etc", "non_gauss.png")

        if override or not os.path.exists(csv_out):
            print(f"Calculating {label} non-Gaussian...")
            function = partial(mde.correlation.non_gaussian_parameter)
            df = com_analysis.shifted_correlation(function)
            df.to_csv(csv_out, index=False)

            log_analysis_yaml(
                log_path=yaml_out,
                analysis_name="Non-Gaussian parameter",
                file_path=csv_out,
                parameters=params,
            )
        else:
            df = pd.read_csv(csv_out)

        if plot_only or not os.path.exists(png_out):
            plot_line(
                output_path=png_out,
                x_data=df.iloc[:, 0],
                y_data=df.drop(df.columns[0], axis=1),
                x_axis_label="t / ns",
                x_axis_scale="log",
                y_axis_label="NGP(t)",
            )

            #     # with pd.ExcelWriter(
            #     #     xlsx_out, engine="openpyxl", mode="a", if_sheet_exists="replace"
            #     # ) as writer:
            #     #     msd_merged.to_excel(writer, sheet_name="MSD", index=False)

        # ============================================
        # =====         Vector Analyses          =====
        # ============================================
        vec_analysis = mdevaluate_analysis.Run_Analysis(
            coords=mde_vectors, selector=selector, segments=num_segments
        )
        # ===== Mean square displacement =====
        os.makedirs(os.path.join(selector_out, "Etc"), exist_ok=True)
        for order in [1]:
            csv_out = os.path.join(
                selector_out, "Etc", f"rot_corr_order_{order}_{atoms[0]}_{atoms[1]}.csv"
            )
            png_out = os.path.join(
                selector_out, "Etc", f"rot_corr_order_{order}_{atoms[0]}_{atoms[1]}.png"
            )

            if override or not os.path.exists(csv_out):
                print(
                    f"Calculating order {order} {label} rotational correlation coefficient..."
                )
                function = partial(
                    mde.correlation.rotational_autocorrelation, order=order
                )
                df = com_analysis.shifted_correlation(function)
                df.to_csv(csv_out, index=False)
                log_analysis_yaml(
                    log_path=yaml_out,
                    analysis_name=f"Rotational correlation order {order}",
                    file_path=csv_out,
                    parameters=params,
                )
            else:
                df = pd.read_csv(csv_out)

            if plot_only or not os.path.exists(png_out):
                plot_line(
                    output_path=png_out,
                    x_data=df.iloc[:, 0],
                    y_data=df.drop(df.columns[0], axis=1),
                    x_axis_label="t / ps",
                    x_axis_scale="log",
                    y_axis_label=r"$F_n(t)$",
                )

""" We can use the axial selector on shifted correlations using the mde_vectors to simplify figuring out what to include & what not to include.

"""

cli.add_command(Run)

if __name__ == "__main__":
    cli()
