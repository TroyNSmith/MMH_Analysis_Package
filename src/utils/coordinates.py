import numpy as np
import sys

from pathlib import Path

sys.path.append(str(Path.cwd().parent))

import mdevaluate as mde


def centers_of_masses(mde_coords: mde.coordinates.CoordinateFrame, res_name: str):
    residue_ids_per_frame = {}

    @mde.coordinates.map_coordinates
    def center_of_masses(coordinates, atom_idxs):
        res_ids = coordinates.residue_ids[atom_idxs]
        masses = coordinates.masses[atom_idxs]
        coords = coordinates.whole[atom_idxs]

        positions = np.array(
            [
                np.bincount(res_ids, weights=c * masses)[1:]
                / np.bincount(res_ids, weights=masses)[1:]
                for c in coords.T
            ]
        ).T[np.bincount(res_ids)[1:] != 0]

        # Store used residue_ids for this frame
        frame_step = coordinates.step
        residue_ids_per_frame.setdefault("residue_ids", {})[frame_step] = np.unique(
            res_ids
        )

        return np.array(positions)

    coords_map = center_of_masses(
        mde_coords,
        atom_idxs=mde_coords.subset(residue_name=res_name).atom_subset.indices,
    ).nojump

    return coords_map


def map_com_residue_ids(mde_coords: mde.coordinates.CoordinateFrame, res_name: str):
    return


def filter_by_z(
    mde_coords: mde.coordinates.CoordinateFrame,
    res_name: str,
    atoms: list[str, str],
    z_lower: float,
    z_upper: float,
) -> tuple[
    mde.coordinates.CoordinatesMap,
    mde.coordinates.CoordinatesMap,
    mde.coordinates.CoordinatesMap,
]:
    """
    Filter out mde coordinates by upper and lower z bounds.

    args:
        mde_coords: MDE coordinates
        res_name: Residue name matching topology
        atoms: Atom names matching topology. Shape 1x2, example: ["O01", "C0O"]
        z_lower: Exact lower z bound for cutoff.
        z_upper: Exact upper z bound for cutoff.

    returns:
        filtered_com: All centers of masses matching 3 search criteria.

    We've set up 3 arrays, mde_com (1), atom_1_coords (2), atom_2_coords (3),

    | X1 Y1 Z1 | | X2 Y2 Z2 | | X3 Y3 Z3 |

    such that each row is correlated across the three frames and corresponds to some residue id, N.
    Which means that for any row, all three arrays have residue id N.
    Consequently, we don't need to know N--all we need to know is that the index of the row meets our filter condition.
    To provide this info, mask_tot is a boolean array (i.e only T or F) with shape M x 1, where M is the number of residues (rows).
    When we apply mask_tot to ANY of the three arrays for a given frame, we will get the exact same number of rows from the exact same residues.
    """

    def selector_z_box(mde_coords: mde.coordinates.CoordinatesMap, map: np.array):
        @mde.coordinates.map_coordinates
        def _selector(frame, map):
            indices = map[frame.step]
            return frame[indices]

        return _selector(mde_coords, map=map)

    mde_com = centers_of_masses(mde_coords=mde_coords, res_name=res_name)
    atom_1_coords = mde_coords.subset(atom_name=atoms[0], residue_name=res_name)
    atom_2_coords = mde_coords.subset(atom_name=atoms[1], residue_name=res_name)
    vector_coords = vectorize_residue(
        mde_coords=mde_coords, res_name=res_name, atoms=atoms
    )

    map = {
        i: (mde_com[i][:, 2] > z_lower)
        & (mde_com[i][:, 2] < z_upper)
        & (atom_1_coords[i][:, 2] > z_lower)
        & (atom_1_coords[i][:, 2] < z_upper)
        & (atom_2_coords[i][:, 2] > z_lower)
        & (atom_2_coords[i][:, 2] < z_upper)
        for i in range(len(mde_coords))
    }

    filtered_com = selector_z_box(mde_com, map)
    filtered_atom_1 = selector_z_box(atom_1_coords, map)
    filtered_atom_2 = selector_z_box(atom_2_coords, map)
    filtered_vectors = selector_z_box(vector_coords, map)

    return filtered_com, filtered_atom_1, filtered_atom_2, filtered_vectors

def multi_radial_selector(atoms, bins: np.ndarray) -> list:
    """
    Selects all of the atoms within a radial bin.

    Args:
        atoms: Atoms to select from.
        bins: NumPy array of the radial bins.

    Returns:
        list: A list of the atoms meeting bin criteria.
    """

    indices = []
    for i in range(len(bins) - 1):
        index = mde.coordinates.selector_radial_cylindrical(
            atoms, r_min=bins[i], r_max=bins[i + 1]
        )
        indices.append(index)
    return indices

class Selectors:
    """
    Selectors that bin atoms based on either their axial position (along z-axis) or radial position (distance from origin in 3D space).
    """

    def __init__(self, selector_type='axial', bins=None, lower=0.0, upper=10.0, n_bins=10, center=None):
        """
        Initialize a selector based on the type of binning required: axial or radial.
        
        Parameters:
        - selector_type: 'axial' or 'radial'
        - bins: Custom bins for either axial or radial selection
        - z_min, z_max, n_bins: For axial binning (if bins are not provided)
        - center: Optional center for radial selection (defaults to origin)
        """
        self.selector_type = selector_type.lower()

        if bins is not None:
            self.bins = np.array(bins)
        else:
            if self.selector_type == 'axial':
                self.bins = np.linspace(lower, upper, n_bins + 1)
            elif self.selector_type == 'radial':
                self.bins = np.linspace(0, np.max([upper, 10]), n_bins + 1)
            else:
                raise ValueError(f"Selector {selector_type} not recognized.")
        
        self.center = center if center is not None else np.array([0.0, 0.0, 0.0])

    def __call__(self, atoms: mde.coordinates.CoordinateFrame) -> list[np.ndarray]:
        """
        Call the selector to return binned indices based on the selector type.
        """
        if self.selector_type == 'axial':
            return self._select_axial(atoms)
        elif self.selector_type == 'radial':
            return self._select_radial(atoms)

    def _select_axial(self, atoms: mde.coordinates.CoordinateFrame) -> list[np.ndarray]:
        """ Select atoms based on their axial (z-axis) position. """
        indices = []
        z = atoms[:, 2]  # z-coordinates
        for i in range(len(self.bins) - 1):
            z_min = self.bins[i]
            z_max = self.bins[i + 1]
            index = np.argwhere((z >= z_min) & (z < z_max)).flatten()
            indices.append(index)
        return indices

    def _select_radial(self, atoms: mde.coordinates.CoordinateFrame) -> list[np.ndarray]:
        """ Select atoms based on their radial distance from the center. """
        indices = []
        for i in range(len(self.bins) - 1):
            index = mde.coordinates.selector_radial_cylindrical(
                atoms, r_min=self.bins[i], r_max=self.bins[i + 1]
            )
            indices.append(index)
        return indices
    
    def get_bins(self) -> np.ndarray:
        """ Return bin edges for selector."""
        return self.bins


def vectorize_residue(
    mde_coords: mde.coordinates.CoordinateFrame,
    res_name: str,
    atoms: list[str],
) -> mde.coordinates.CoordinatesMap:
    """
    Process and save mdevaluate indices/vectors.

    Args:
        mde_trajectory: Trajectory object initialized by mdevaluate.
        residue: Name of the residue of interest.
        atom1: First reference atom for center of mass.
        atom2: Second reference atom for center of mass.

    Returns:
        NDArray: NumPy array containing the center of mass coordinates for selected residues.
    """
    atom_1_indices = mde_coords.subset(
        atom_name=atoms[0], residue_name=res_name
    ).atom_subset.indices
    atom_2_indices = mde_coords.subset(
        atom_name=atoms[1], residue_name=res_name
    ).atom_subset.indices
    vectorized_coords = mde.coordinates.vectors(
        mde_coords,
        atom_indices_a=atom_1_indices,
        atom_indices_b=atom_2_indices,
        normed=True,
    )

    return vectorized_coords
