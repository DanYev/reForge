"""File: mmmd.py

Description:
    This module provides classes and functions for setting up, running, and
    analyzing molecular dynamics (MD) simulations using GROMACS. The main
    classes include:

      - Mm: Provides methods to prepare simulation files, process PDB
        files, run GROMACS commands, and perform various analyses on MD data.
      - MmRun: A subclass of GmxSystem dedicated to executing MD simulations and
        performing post-processing tasks (e.g., RMSF, RMSD, covariance analysis).

Usage:
    Import this module and instantiate the MmSystem or MmRun classes to set up
    and run your MD simulations.

Author: DY
"""

import ctypes
import logging
import os
from pathlib import Path
import sys
from typing import Any, Optional
import numpy as np
import MDAnalysis as mda
from MDAnalysis.coordinates.memory import MemoryReader
from MDAnalysis.lib.util import get_ext
from MDAnalysis.lib.mdamath import triclinic_box
import openmm as mm
from openmm import app, unit
from pdbfixer.pdbfixer import PDBFixer
from reforge.utils import timeit, memprofit
from reforge.mdsystem.mdsystem import MDSystem, MDRun

logger = logging.getLogger(__name__)


class MmSystem(MDSystem):
    """Subclass for OpenMM"""

    def __init__(self, sysdir, sysname, **kwargs):
        """Initialize the MD system with required directories and file paths."""
        super().__init__(sysdir, sysname)
        
    def prepare_files(self, *args, **kwargs):
        """Extension for OpenMM system"""
        super().prepare_files(*args, **kwargs)

    def clean_pdb(self, pdb_file, 
            remove_heterogens=True,
            add_missing_residues=False,
            replace_nonstandard_residues=True,
            add_missing_atoms=False, 
            add_hydrogens=False, 
            pH=7.0, **kwargs):
        """Clean the starting PDB file using PDBfixer by OpenMM.

        Parameters
        ----------
        pdb_file : str
            Path to the input PDB file.
        add_missing_atoms : bool, optional
            Whether to add missing atoms (default: False).
        add_hydrogens : bool, optional
            Whether to add missing hydrogens (default: False).
        pH : float, optional
            pH value for adding hydrogens (default: 7.0).
        **kwargs : dict, optional
            Additional keyword arguments (ignored).
        """
        logger.info("Cleaning the PDB")
        logger.info(f"Processing {pdb_file}")
        pdb = PDBFixer(filename=str(pdb_file))
        if remove_heterogens:
            logger.info("Removing heterogens...")
            pdb.removeHeterogens(False)
        pdb.missingResidues = {}
        if add_missing_residues:
            logger.info("Looking for missing residues...")
            pdb.findMissingResidues()
        if replace_nonstandard_residues:
            logger.info("Replacing non-standard residues...")
            pdb.findNonstandardResidues()
            pdb.replaceNonstandardResidues()
        if add_missing_atoms:
            logger.info("Adding missing atoms...")
            pdb.findMissingAtoms()
            pdb.addMissingAtoms()
        if add_hydrogens:
            logger.info("Adding missing hydrogens...")
            pdb.addMissingHydrogens(pH)  
        topology = pdb.topology
        positions = pdb.positions
        with open(self.inpdb, "w", encoding="utf-8") as outfile:
            app.PDBFile.writeFile(topology, positions, outfile)
        logger.info(f"Written cleaned PDB to {self.inpdb}")


################################################################################
# MmRun class
################################################################################

class MmRun(MDRun):
    def __init__(self, sysdir, sysname, runname):
        """Initializes the MD run environment with additional directories for analysis.

        Parameters
        ----------
            sysdir (str): Base directory for the system.
            sysname (str): Name of the MD system.
            runname (str): Name for the MD run.
        """
        super().__init__(sysdir, sysname, runname)
        self.sysxml = self.root / "system.xml"
        self.systop = self.root / "system.top"
        self.sysndx = self.root / "system.ndx"
        self.mdpdir = self.root / "mdp"
        self.str = self.rundir / "mdc.pdb"  # Structure file
        self.trj = self.rundir / "mdc.trr"  # Trajectory file
        self.trj = self.trj if self.trj.exists() else self.rundir / "mdc.xtc"
    
    def get_std_reporters(self, append, prefix='md', nlog=10000, nchk=10000, **kwargs):
        kwargs.setdefault("step", True)
        kwargs.setdefault("time", True)
        kwargs.setdefault("elapsedTime", True)
        kwargs.setdefault("potentialEnergy", True)
        kwargs.setdefault("temperature", True)
        kwargs.setdefault("density", False)
        log_file = os.path.join(self.rundir, f"{prefix}.log")
        xml_file = os.path.join(self.rundir, f"{prefix}.xml")
        log_reporter = app.StateDataReporter(log_file, nlog, append=append, **kwargs)
        stderr_reporter = app.StateDataReporter(sys.stderr, nlog, append=False, **kwargs)
        xml_reporter = app.CheckpointReporter(xml_file, nchk, writeState=True)
        reporters = [xml_reporter, log_reporter, stderr_reporter]
        return reporters

    def save_state(self, simulation, prefix):
        """Save OpenMM simulation state XML to ``<rundir>/<prefix>.xml``."""
        out_xml = self.rundir / f"{prefix}.xml"
        simulation.saveState(str(out_xml))

    @memprofit(level=logging.INFO)
    @timeit(level=logging.INFO, unit='auto')
    def em(self, simulation, tolerance=10, max_iterations=1000):
        """Perform energy minimization for the simulation.

        Parameters
        ----------
        simulation : openmm.app.Simulation
            The simulation object.
        tolerance [kJ/nm/mol] : float, optional
            RMSF force tolerance for energy minimization (default: 10).
        max_iterations : int, optional
            Maximum number of iterations (default: 1000).

        Notes
        -----
        Minimizes the energy, saves the minimized state, and logs progress.
        """
        logger.info("Minimizing energy...")
        simulation.minimizeEnergy(tolerance=tolerance, maxIterations=max_iterations)
        self.save_state(simulation, "em")
        logger.info("Minimization completed.")

    @memprofit(level=logging.INFO)
    @timeit(level=logging.INFO, unit='auto')
    def hu(self, simulation, temperature, 
            n_cycles=100, steps_per_cycle=100, **kwargs):
        """Run equilibration.

        Parameters
        ----------
        simulation : openmm.app.Simulation
            The simulation object.
        nsteps : int, optional
            Number of steps for equilibration (default: 10000).
        **kwargs : dict, optional
            Additional keyword arguments.
        Notes
        -----
        Loads the minimized state, runs heatup, and saves the final state.
        """
        logger.info("Heating up the system...")
        in_xml = os.path.join(self.rundir, "em.xml")
        simulation.loadState(in_xml)
        for i in range(n_cycles):
            simulation.integrator.setTemperature(temperature*i/n_cycles)
            simulation.step(steps_per_cycle)
        self.save_state(simulation, "hu")
        logger.info("Heatup completed.")

    @memprofit(level=logging.INFO)
    @timeit(level=logging.INFO, unit='auto')
    def eq(self, simulation, 
            n_cycles=100, steps_per_cycle=100, **kwargs):
        """Run equilibration.

        Parameters
        ----------
        simulation : openmm.app.Simulation
            The simulation object.
        nsteps : int, optional
            Number of steps for equilibration (default: 10000).
        **kwargs : dict, optional
            Additional keyword arguments.

        Notes
        -----
        Loads the heated state, runs equilibration, and saves the equilibrated state.
        """
        logger.info("Starting equilibration...")
        in_xml = str(self.rundir / "hu.xml")
        simulation.loadState(in_xml)
        enum = enumerate(simulation.system.getForces()) 
        idx, bb_restraint = [(idx, f) for idx, f in enum if f.getName() == 'BackboneRestraint'][0]
        fc = bb_restraint.getGlobalParameterDefaultValue(0)
        fcname = bb_restraint.getGlobalParameterName(0)
        for i in range(n_cycles):
            simulation.step(steps_per_cycle)
            new_fc = fc * (1 - (i + 1) / n_cycles)
            simulation.context.setParameter(fcname, new_fc)
        # Remove the restraints and reinitialize context - we need to get rib of bb_fc
        simulation.system.removeForce(idx)
        state = simulation.context.getState(getPositions=True, getVelocities=True)
        simulation.context.reinitialize(preserveState=False)
        simulation.context.setPositions(state.getPositions())
        simulation.context.setVelocities(state.getVelocities())
        simulation.context.setPeriodicBoxVectors(*state.getPeriodicBoxVectors())
        simulation.saveState(str(self.rundir / "eq.xml"))
        logger.info("Equilibration completed.")
 
    @memprofit(level=logging.INFO)
    @timeit(level=logging.INFO, unit='auto')
    def extend(self, simulation, curr_prefix, next_prefix, until_time: Any = 1000, nsteps=None, **kwargs):
        """Extend production MD simulation"""
        logger.info("Extending run...")
        in_xml = os.path.join(self.rundir, f"{curr_prefix}.xml")
        simulation.loadState(in_xml)
        state = simulation.context.getState()
        curr_time = state.getTime()
        if nsteps is None:
            dt = simulation.integrator.getStepSize()
            if not unit.is_quantity(until_time):
                until_time = until_time * unit.picoseconds
            logger.info("Current time: %s", curr_time)
            logger.info("Extend until: %s", until_time)
            nsteps = int(round((until_time - curr_time) / dt))
            if nsteps <= 0:
                logger.warning("Current simulation is longer than UNTIL_TIME, exiting!")
                sys.exit(0)
        logger.info(f"Number of steps left: %s", nsteps)
        simulation.step(nsteps)
        out_xml = self.rundir / f"{next_prefix}.xml"
        simulation.saveState(str(out_xml))
        logger.info("Production completed.")

############################################################################################# 
### Custom OpenMM trajectory reporter for saving velocities along with the coordinates ###
#############################################################################################

class MmReporter(object):
    """Most of this code is adapted from https://github.com/sef43/openmm-mdanalysis-reporter.
    MmReporter outputs a series of frames from a Simulation to any file format supported by MDAnalysis.
    To use it, create an MmReporter, then add it to the Simulation's list of reporters.
    """
    def __init__(
        self,
        file,
        reportInterval,
        enforcePeriodicBox=None,
        selection: Optional[str] = None,
        writer_kwargs: Optional[dict[str, Any]] = None,
        flush: bool = True,
    ):
        """Create an MmReporter.
        Parameters
        ----------
        file : str or Path
            The file to write to
        reportInterval : int
            The interval (in time steps) at which to write frames
        enforcePeriodicBox : bool, optional
            Specifies whether particle positions should be translated so the center of every molecule
            lies in the same periodic box. If None (the default), OpenMM decides automatically based
            on whether the system uses periodic boundary conditions.
        selection : str, optional
            MDAnalysis selection string (https://docs.mdanalysis.org/stable/documentation_pages/selections.html)
            passed to MDAnalysis.Universe.select_atoms. If None (the default), all atoms are selected.
        writer_kwargs : dict, optional
            Additional keyword arguments to pass to the MDAnalysis.Writer object.
        flush : bool, optional
            If True (default), flush writer buffers (including C stdio buffers for XDR writers)
            after each reported frame so trajectories are readable mid-run and survive job kills.
        """
        self._reportInterval = int(reportInterval)
        self._enforcePeriodicBox = enforcePeriodicBox
        self._filename = str(file)
        _, ext = get_ext(self._filename)
        self._ext = ext.lower()
        self._save_velocities = self._ext == "trr"
        self._flush = flush
        self._topology = None
        self._nextModel = 0
        self._mdaUniverse = None
        self._mdaWriter = None
        self._selection = selection
        self._atomGroup = None
        self._writer_kwargs = dict(writer_kwargs) if writer_kwargs else {}
        self._libc = None

    def _flush_writer(self):
        """Flush writer buffers, including C stdio buffers used by XDR writers."""
        if self._mdaWriter is None:
            return
        flush_fn = getattr(self._mdaWriter, "flush", None)
        if callable(flush_fn):
            flush_fn()
            return
        # Some MDAnalysis writers expose a Python file handle via _file.
        file_handle = getattr(self._mdaWriter, "_file", None)
        handle_flush = getattr(file_handle, "flush", None)
        if callable(handle_flush):
            handle_flush()
            return
        # MDAnalysis TRRWriter/XTCWriter wrap C libmdaxdr (libc FILE*),
        # which does not expose a Python flush() method.
        try:
            if self._libc is None:
                libc = ctypes.CDLL(None)
                libc.fflush.argtypes = [ctypes.c_void_p]
                libc.fflush.restype = ctypes.c_int
                self._libc = libc
            self._libc.fflush(None)
        except Exception:
            pass

    def describeNextReport(self, simulation):
        """Get information about the next report this object will generate.
        Parameters
        ----------
        simulation : Simulation
            The Simulation to generate a report for
        Returns
        -------
        tuple
            A six element tuple. The first element is the number of steps
            until the next report. The next four elements specify whether
            that report will require positions, velocities, forces, and
            energies respectively. The final element specifies whether
            positions should be wrapped to lie in a single periodic box.
        """
        steps = self._reportInterval - simulation.currentStep % self._reportInterval
        return (
            steps,
            True,
            self._save_velocities,
            False,
            False,
            self._enforcePeriodicBox,
        )

    def report(self, simulation, state):
        """Generate a report.

        Parameters
        ----------
        simulation : Simulation
            The Simulation to generate a report for
        state : State
            The current state of the simulation
        """
        if self._mdaUniverse is None:
            self._topology = simulation.topology
            dt = (
                simulation.integrator.getStepSize() * self._reportInterval
            ).value_in_unit(unit.picosecond)
            n_atoms = simulation.topology.getNumAtoms()
            coords = np.zeros((1, n_atoms, 3), dtype=np.float32)
            vels = (
                np.zeros((1, n_atoms, 3), dtype=np.float32)
                if self._save_velocities
                else None
            )
            # Use MemoryReader instead of format='OPENMMSIMULATION' so the Universe
            # does not hold a strong reference back to `simulation`, which would
            # create a reference cycle preventing __del__ from closing the writer.
            self._mdaUniverse = mda.Universe(
                simulation.topology,
                coords,
                topology_format="OPENMMTOPOLOGY",
                format=MemoryReader,
                velocities=vels,
                dt=dt,
            )
            if self._selection is not None:
                self._atomGroup = self._mdaUniverse.select_atoms(self._selection)
            else:
                self._atomGroup = self._mdaUniverse.atoms
            assert self._atomGroup is not None
            self._mdaWriter = mda.Writer(
                self._filename,
                n_atoms=len(self._atomGroup),
                **self._writer_kwargs,
            )

        atoms = self._mdaUniverse.atoms
        assert atoms is not None
        assert self._mdaWriter is not None

        # Update positions (OpenMM nm -> MDAnalysis Angstroms)
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        atoms.positions = positions

        # Update velocities when writing formats that store them (nm/ps -> A/ps)
        if self._save_velocities:
            velocities = state.getVelocities(asNumpy=True).value_in_unit(
                unit.angstrom / unit.picosecond
            )
            atoms.velocities = velocities

        # Update box vectors for periodic systems (preserve valid obtuse triclinic angles)
        ts = self._mdaUniverse.trajectory.ts
        if simulation.system.usesPeriodicBoundaryConditions():
            box_vectors = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(
                unit.angstrom
            )
            box_dimensions = triclinic_box(*box_vectors)
            self._mdaUniverse.dimensions = box_dimensions
            ts.dimensions = box_dimensions
        else:
            ts.dimensions = None

        # Set timestep metadata
        ts.time = state.getTime().value_in_unit(unit.picosecond)
        ts.frame = self._nextModel
        ts.data["step"] = simulation.currentStep

        # Write frame to trajectory file
        self._mdaWriter.write(self._atomGroup)
        if self._flush:
            self._flush_writer()
        self._nextModel += 1

    def close(self):
        """Close the underlying trajectory writer cleanly."""
        if self._mdaWriter is not None:
            try:
                self._mdaWriter.close()
            finally:
                self._mdaWriter = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


############################################################################################# 
### Trajectory conversion and fitting ###
#############################################################################################

def convert_trajectories(topology, trajectories, out_topology, out_trajectory, ref_top=None,
        selection="name CA", start=None, stop=None, step=1, skip_selection=False, fit=True):
    """
    Convert and fit trajectories using MDAnalysis.
    
    Parameters:
    - topology: str, path to the input topology file (e.g., PDB)
    - trajectories: list of str, paths to input trajectory files (e.g., XTC, TRR)
    - out_topology: str, path to the output topology file
    - out_trajectory: str, path to the output trajectory file
    - selection: str, atom selection string for MDAnalysis
    - step: int, step interval for saving frames
    - fit: bool, whether to fit the trajectory to the reference structure
    """
    out_trajectory = Path(out_trajectory)
    tmp_traj = out_trajectory.parent / ('temp_traj' + out_trajectory.suffix)
    logger.info(f'Converting trajectory with selection: {selection}')
    _trjconv_selection(trajectories, topology, tmp_traj, out_topology, 
        selection=selection, start=start, stop=stop, step=step)
    if fit:
        logger.info('Fitting trajectory to reference structure')
        transform_vels = str(out_trajectory).endswith('.trr') # True for .trr files
        _trjconv_fit(tmp_traj, out_topology, out_trajectory, 
            ref_top=ref_top, selection=selection, transform_vels=transform_vels)
        os.remove(tmp_traj)
    else:
        os.rename(tmp_traj, out_trajectory)


def _first_valid_time(input_top, traj_path):
    """Return the timestamp (ps) of the first readable frame in a trajectory, or None."""
    try:
        u = mda.Universe(str(input_top), str(traj_path))
        for ts in u.trajectory:
            return float(ts.time)
    except Exception as exc:
        logger.warning("Could not read first frame from %s: %s", traj_path, exc)
    return None


def _trjconv_selection(input_traj, input_top, output_traj, output_top, selection="name CA", start=None, stop=None, step=1):
    # Load topology separately to get dimensions
    top_u = mda.Universe(str(input_top))
    selected_atoms = top_u.select_atoms(selection)
    selected_atoms.write(str(output_top))
    n_atoms = selected_atoms.n_atoms

    traj_list = (
        [input_traj]
        if isinstance(input_traj, (str, os.PathLike))
        else list(input_traj)
    )
    step = 1 if step is None else int(step)
    start_idx = 0 if start is None else int(start)
    stop_idx = None if stop is None else int(stop)

    # Pre-scan start times so overlapping post-checkpoint frames from an aborted
    # run are trimmed at the start of the next continuation file (like gmx trjcat).
    start_times = [_first_valid_time(input_top, p) for p in traj_list]
    time_tol = 1e-5  # ps tolerance for float32 timestamps in TRR/XTC

    global_idx = 0
    written = 0
    with mda.Writer(str(output_traj), n_atoms=n_atoms) as writer:
        for i, traj_path in enumerate(traj_list):
            curr_start = start_times[i]
            if curr_start is None:
                logger.warning("Skipping unreadable or empty trajectory: %s", traj_path)
                continue

            cutoff_time = None
            for next_start in start_times[i + 1:]:
                if next_start is not None:
                    if next_start > curr_start + time_tol:
                        cutoff_time = next_start - time_tol
                    break

            u = mda.Universe(str(input_top), str(traj_path))
            ag = u.select_atoms(selection)
            expected_len = len(u.trajectory)
            read_count = 0
            stopped_early = False
            try:
                for ts in u.trajectory:
                    read_count += 1
                    if cutoff_time is not None and ts.time >= cutoff_time:
                        logger.info(
                            "Trimming %s at t=%.4f ps (overlap with continuation starting at %.4f ps)",
                            traj_path,
                            ts.time,
                            cutoff_time + time_tol,
                        )
                        stopped_early = True
                        break
                    if stop_idx is not None and global_idx >= stop_idx:
                        stopped_early = True
                        break
                    if global_idx >= start_idx and (global_idx - start_idx) % step == 0:
                        writer.write(ag)
                        written += 1
                        if global_idx % 1000 == 0:
                            logger.info("Current frame: %s at %s ns", global_idx, ts.time / 1000)
                    global_idx += 1
            except (EOFError, OSError) as exc:
                logger.warning(
                    "Trajectory %s ended prematurely after %d frame(s) (%s); continuing with remaining files.",
                    traj_path,
                    read_count,
                    exc,
                )
            else:
                if not stopped_early and read_count < expected_len:
                    logger.warning(
                        "Trajectory %s appears truncated (%d/%d readable frames); kept valid frames.",
                        traj_path,
                        read_count,
                        expected_len,
                    )

            if stop_idx is not None and global_idx >= stop_idx:
                break

    logger.info(
        "Saved %d frames (selection '%s') to %s and topology to %s",
        written,
        selection,
        output_traj,
        output_top,
    )


def _trjconv_fit(input_traj, input_top, output_traj, ref_top=None, selection='name CA', transform_vels=False):
    logger.info("Loading the universe...")
    u = mda.Universe(input_top, input_traj)
    ag = u.select_atoms(selection)
    if not ref_top:
        ref_top = input_top
    ref_u = mda.Universe(ref_top) 
    ref_ag = ref_u.select_atoms(selection)

    def _has_valid_box(ts):
        """Return True if timestep has usable periodic box dimensions."""
        dims = getattr(ts, 'dimensions', None)
        if dims is None:
            return False
        try:
            dims = np.asarray(dims, dtype=float)
        except Exception:
            return False
        if dims.shape[0] < 3:
            return False
        # MDAnalysis typically uses [lx, ly, lz, alpha, beta, gamma]
        # Consider missing if any length is 0/NaN.
        lengths = dims[:3]
        return np.all(np.isfinite(lengths)) and np.all(lengths > 0)

    ref_dims = getattr(ref_u, 'dimensions', None)
    if ref_dims is None or not np.all(np.isfinite(np.asarray(ref_dims, dtype=float)[:3])) or np.any(np.asarray(ref_dims, dtype=float)[:3] <= 0):
        logger.warning('Reference universe has no valid box dimensions; PBC-dependent transforms may be incorrect.')
        ref_dims = None
    ref_pos = ref_ag.positions.copy()
    ref_mean = ref_pos.mean(axis=0)
    logger.info("Converting/Writing Trajectory...")
    with mda.Writer(str(output_traj), ag.n_atoms) as W:
        for ts in u.trajectory:
            # Some trajectories (or some readers) don't carry unit cell info.
            # If so, copy it from the reference before writing.
            if (not _has_valid_box(ts)) and ref_dims is not None:
                ts.dimensions = ref_dims
            # Compute Kabsch rotation on the unaligned coordinates so both
            # positions and velocities receive the exact same rotation.
            mob_pos = ag.positions
            mob_mean = mob_pos.mean(axis=0)
            R = _kabsch_rotation(mob_pos, ref_pos)
            ag.positions = (mob_pos - mob_mean) @ R.T + ref_mean
            if transform_vels and ts.has_velocities:
                ag.velocities = ag.velocities @ R.T
            W.write(ag)
            if ts.frame % 1000 == 0:
                frame = ts.frame
                time_ns = ts.time / 1000
                logger.info(f"Current frame: %s at %s ns", frame, time_ns)
    logger.info("Done!")


def _tranform_velocities(vels, poss, ref_poss):
    R = _kabsch_rotation(poss, ref_poss)
    vels_aligned = vels @ R.T
    return vels_aligned


def _kabsch_rotation(P, Q):
    """
    Return the 3x3 rotation matrix R that aligns P onto Q (both Nx3) after
    removing centroids: (P - P.mean(0)) @ R.T ~= (Q - Q.mean(0)).
    """
    # subtract centroids
    Pc = P - P.mean(axis=0)
    Qc = Q - Q.mean(axis=0)
    # covariance and SVD
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    # right-handed correction
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R 

############################################################################################# 
### Utility functions ###
#############################################################################################

def _sanitize_box_angles(angles):
    """ Ensure box angles correspond to first quadrant
    See `discussion on unitcell angles <https://github.com/MDAnalysis/mdanalysis/pull/2917/files#r620558575>`_
    """
    inverted = 180 - angles
    return np.min(np.array([angles, inverted]), axis=0)


def get_platform_info(platform=None):
    """Report OpenMM platform and hardware information."""
    info = {}
    # Get number of available platforms and their names
    num_platforms = mm.Platform.getNumPlatforms()
    info['available_platforms'] = [mm.Platform.getPlatform(i).getName() 
                                 for i in range(num_platforms)]
    # Pick platform.
    # If caller provided an OpenMM Platform, respect it.
    if platform is not None:
        try:
            info['platform'] = platform.getName()
        except Exception:
            info['platform'] = str(platform)
    else:
        # Try to get the fastest platform (usually CUDA or OpenCL)
        for platform_name in ['CUDA', 'OpenCL', 'CPU']:
            try:
                platform = mm.Platform.getPlatformByName(platform_name)
                info['platform'] = platform_name
                break
            except Exception:
                continue
        if platform is None:
            platform = mm.Platform.getPlatform(0)
            info['platform'] = platform.getName()
    # Get platform properties
    info['properties'] = {}
    # Prefer supported API: list property names and query defaults.
    # Note: some properties (e.g., DeviceName) are only available via
    # getPropertyValue(Context, name), which we intentionally avoid here.
    try:
        prop_names = list(platform.getPropertyNames())
    except Exception:
        prop_names = []
    for name in prop_names:
        try:
            info['properties'][name] = platform.getPropertyDefaultValue(name)
        except Exception:
            # Some platforms expose names that don't have defaults.
            continue
    # Optional extra: record CUDA runtime version when available.
    cuda_version = getattr(mm.version, 'cuda', None)
    if info['platform'] == 'CUDA' and cuda_version is not None:
        info['properties'].setdefault('cuda_version', cuda_version)
    # Get OpenMM version
    info['openmm_version'] = mm.version.full_version
    # Log the information
    logger.info("OpenMM Platform Information:")
    logger.info(f"Available Platforms: {', '.join(info['available_platforms'])}")
    logger.info(f"Selected Platform: {info['platform']}")
    logger.info(f"OpenMM Version: {info['openmm_version']}")
    logger.info("Platform Properties:")
    for key, value in info['properties'].items():
        logger.info(f"  {key}: {value}")
    return info

