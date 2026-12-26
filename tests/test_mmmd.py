"""
Test Suite for reforge.mdsystem.mmmd Package and mm_md Workflow
=====================================
"""

from pathlib import Path
import pytest
import shutil
import signal
import subprocess
import sys
import os
import errno
import time
import numpy as np
import MDAnalysis as mda
import openmm as mm
from openmm import app, unit
from reforge.mdsystem.mmmd import MmSystem, MmRun, MmReporter, convert_trajectories

# Add the project root to Python path to find workflows
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
from workflows import mm_md
from workflows.mm_md import INPDB  # Import the constant

# Create a mm_md instance for testing.
sysdir = 'tests'
sysname = 'mm_sys'
runname = 'mm_run'
mdsys = MmSystem(sysdir, sysname)
mdrun = MmRun(sysdir, sysname, runname)
in_pdb = Path('workflows').resolve() / 'structures' / '1PZP.pdb'


@pytest.fixture(scope="module", autouse=True)
def cleanup_test_files():
    """Setup and cleanup test files"""
    if mdsys.root.exists():
        shutil.rmtree(mdsys.root)
    yield mdsys  # This runs the tests
    # os.chdir(project_root)  # Ensure we're back in the project root before cleanup
    # shutil.rmtree(mdsys.root) # Need them for the next tests

def test_setup_aa():
    mdsys.prepare_files()
    shutil.copy(in_pdb, mdsys.root / INPDB)
    mm_md.setup_aa(sysdir, sysname)
    assert mdsys.syspdb.exists()

def test_md_nve():
    mm_md.md_nve(sysdir, sysname, runname, nsteps=10000)  
    md_file = mdrun.rundir / 'md.trr'
    assert md_file.exists()
    
def test_md_npt():
    mm_md.md_npt(sysdir, sysname, runname, nsteps=10000)
    md_file = mdrun.rundir / 'md.trr'
    assert md_file.exists()

def test_extend():
    mm_md.extend(sysdir, sysname, runname, until_time=40) # in ps
    md_file = mdrun.rundir / 'md_1.trr'
    assert md_file.exists()

def test_trjconv():
    mm_md.trjconv(sysdir, sysname, runname)
    samples_file = mdrun.rundir / 'samples.trr'
    top_file = mdrun.rundir / 'topology.pdb'
    assert samples_file.exists()
    assert top_file.exists()


# ---------------------------------------------------------------------------
# Fast small-system CPU tests for MmReporter, extension, and concatenation
# ---------------------------------------------------------------------------

def _build_small_periodic_system():
    """Create a tiny 3-residue periodic OpenMM system that runs fast on CPU."""
    top = app.Topology()
    chain = top.addChain("A")
    prev_c = None
    atoms = []
    for r in range(3):
        res = top.addResidue("ALA", chain)
        n_atom = top.addAtom("N", app.element.nitrogen, res)
        ca_atom = top.addAtom("CA", app.element.carbon, res)
        c_atom = top.addAtom("C", app.element.carbon, res)
        o_atom = top.addAtom("O", app.element.oxygen, res)
        top.addBond(n_atom, ca_atom)
        top.addBond(ca_atom, c_atom)
        top.addBond(c_atom, o_atom)
        if prev_c is not None:
            top.addBond(prev_c, n_atom)
        prev_c = c_atom
        atoms.extend([n_atom, ca_atom, c_atom, o_atom])

    box = ([3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0])
    top.setPeriodicBoxVectors(box * unit.nanometer)

    system = mm.System()
    system.setDefaultPeriodicBoxVectors(*[v * unit.nanometer for v in box])
    for _ in atoms:
        system.addParticle(12.0)

    bonds = mm.HarmonicBondForce()
    for a1, a2 in top.bonds():
        bonds.addBond(a1.index, a2.index, 0.15, 10000.0)
    system.addForce(bonds)

    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(1.0 * unit.nanometer)
    for _ in atoms:
        nb.addParticle(0.0, 0.3, 0.1)
    system.addForce(nb)

    positions = [
        [0.5 + 0.12 * i, 0.5 + 0.08 * (i % 3), 0.5 + 0.05 * (i % 2)]
        for i in range(len(atoms))
    ] * unit.nanometer
    return top, system, positions


def _make_cpu_simulation(top, system, dt_ps=0.002):
    integrator = mm.LangevinMiddleIntegrator(
        300.0 * unit.kelvin, 1.0 / unit.picosecond, dt_ps * unit.picosecond
    )
    integrator.setRandomNumberSeed(42)
    return app.Simulation(top, system, integrator, mm.Platform.getPlatformByName("CPU"))


@pytest.mark.parametrize("ext", ["trr", "xtc"])
def test_mmreporter_extend_and_convert(tmp_path, ext):
    """Run a short sim on a small system, extend it twice, concatenate & convert, and verify."""
    top, system, positions = _build_small_periodic_system()
    run = MmRun(str(tmp_path), "small_sys", f"run_{ext}")
    run.rundir.mkdir(parents=True, exist_ok=True)

    full_pdb = run.rundir / "sys.pdb"
    with open(full_pdb, "w") as f:
        app.PDBFile.writeFile(top, positions, f)
    sel_pdb = run.rundir / "md.pdb"
    mda.Universe(str(full_pdb)).select_atoms("protein").write(str(sel_pdb))

    # 1. Initial short run: 20 steps (0.04 ps), report every 5 steps -> 4 frames
    trj0 = run.rundir / f"md.{ext}"
    sim = _make_cpu_simulation(top, system)
    sim.context.setPositions(positions)
    sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin, 42)
    rep0 = MmReporter(trj0, reportInterval=5, selection="protein", flush=True)
    sim.reporters.append(rep0)
    sim.step(20)
    assert trj0.stat().st_size > 0, "Trajectory should be flushed mid-run before close()"
    sim.saveState(str(run.rundir / "md.xml"))
    rep0.close()

    # 2. First extension: 0.04 -> 0.08 ps -> +4 frames
    trj1 = run.rundir / f"md_1.{ext}"
    sim1 = _make_cpu_simulation(top, system)
    with MmReporter(trj1, reportInterval=5, selection="protein", flush=True) as rep1:
        sim1.reporters.append(rep1)
        run.extend(sim1, curr_prefix="md", next_prefix="md_1", until_time=0.08 * unit.picoseconds)

    # 3. Second extension: 0.08 -> 0.12 ps -> +4 frames (unitless until_time also tested)
    trj2 = run.rundir / f"md_2.{ext}"
    sim2 = _make_cpu_simulation(top, system)
    with MmReporter(trj2, reportInterval=5, selection="protein", flush=True) as rep2:
        sim2.reporters.append(rep2)
        run.extend(sim2, curr_prefix="md_1", next_prefix="md_2", until_time=0.12)

    # 4. Concatenate and convert with fitting
    out_top = run.rundir / "topology.pdb"
    out_trj = run.rundir / f"samples.{ext}"
    convert_trajectories(
        sel_pdb,
        [trj0, trj1, trj2],
        out_top,
        out_trj,
        selection="name CA",
        step=1,
        fit=True,
    )

    assert out_top.exists()
    assert out_trj.exists()

    u = mda.Universe(str(out_top), str(out_trj))
    assert u.atoms is not None
    assert u.atoms.n_atoms == 3
    assert len(u.trajectory) == 12

    times = []
    for ts in u.trajectory:
        times.append(ts.time)
        assert np.all(np.isfinite(ts.positions))
        np.testing.assert_allclose(ts.dimensions, [30.0, 30.0, 30.0, 90.0, 90.0, 90.0], atol=1e-2)
        if ext == "trr":
            assert ts.has_velocities
            assert np.all(np.isfinite(ts.velocities))
            assert np.linalg.norm(ts.velocities) > 0.0

    times = np.array(times)
    expected_times = np.arange(1, 13) * 0.01
    np.testing.assert_allclose(times, expected_times, atol=1e-5)


def test_mmreporter_abrupt_kill_extend_and_convert(tmp_path):
    """Simulate a SLURM SIGKILL mid-run (plus mid-frame truncation), extend from checkpoint, and convert."""
    run = MmRun(str(tmp_path), "kill_sys", "kill_run")
    run.rundir.mkdir(parents=True, exist_ok=True)

    full_pdb = run.rundir / "sys.pdb"
    trj0 = run.rundir / "md.trr"
    chk_xml = run.rundir / "md.xml"

    # Run initial simulation in a subprocess so we can abruptly SIGKILL it
    # AFTER checkpointing at step 10 (0.02 ps) and writing further frames to md.trr.
    worker_script = tmp_path / "run_and_wait.py"
    worker_script.write_text(
        "import sys, time\n"
        "from pathlib import Path\n"
        "import openmm as mm\n"
        "from openmm import app, unit\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "from reforge.mdsystem.mmmd import MmReporter\n"
        "from tests.test_mmmd import _build_small_periodic_system, _make_cpu_simulation\n"
        "full_pdb, trj_path, chk_path = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "top, system, positions = _build_small_periodic_system()\n"
        "with open(full_pdb, 'w') as f:\n"
        "    app.PDBFile.writeFile(top, positions, f)\n"
        "sim = _make_cpu_simulation(top, system)\n"
        "sim.context.setPositions(positions)\n"
        "sim.context.setVelocitiesToTemperature(300.0 * unit.kelvin, 42)\n"
        "sim.reporters.append(MmReporter(trj_path, reportInterval=5, selection='protein', flush=True))\n"
        "sim.reporters.append(app.CheckpointReporter(chk_path, 20, writeState=True))\n"
        "sim.step(30)  # checkpoint written at 0.04 ps; md.trr flushed through 0.06 ps\n"
        "print('READY_FOR_KILL', flush=True)\n"
        "for _ in range(100):\n"
        "    sim.step(5)\n"
        "    time.sleep(0.05)\n"
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(project_root) + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.Popen(
        [sys.executable, str(worker_script), str(full_pdb), str(trj0), str(chk_xml)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None and proc.stderr is not None
    ready_line = proc.stdout.readline().strip()
    assert ready_line == "READY_FOR_KILL", f"Worker failed: {proc.stderr.read()}"
    proc.send_signal(signal.SIGKILL)
    proc.wait()

    # Check that md.trr was flushed and is readable despite SIGKILL
    assert trj0.exists() and trj0.stat().st_size > 0
    assert chk_xml.exists()

    sel_pdb = run.rundir / "md.pdb"
    mda.Universe(str(full_pdb)).select_atoms("protein").write(str(sel_pdb))
    u0 = mda.Universe(str(sel_pdb), str(trj0))
    assert len(u0.trajectory) >= 6  # at least 0.01..0.06 ps flushed before SIGKILL

    # Extend from the last checkpoint (0.04 ps) up to 0.10 ps -> md_1.trr starts at 0.05 ps
    # (intentionally overlapping the post-checkpoint 0.05, 0.06 ps frames in md.trr)
    top, system, _ = _build_small_periodic_system()
    trj1 = run.rundir / "md_1.trr"
    sim1 = _make_cpu_simulation(top, system)
    with MmReporter(trj1, reportInterval=5, selection="protein", flush=True) as rep1:
        sim1.reporters.append(rep1)
        run.extend(sim1, curr_prefix="md", next_prefix="md_1", until_time=0.10 * unit.picoseconds)

    # Case A: Concatenate SIGKILLed md.trr (with overlapping frames) + md_1.trr
    out_top = run.rundir / "topology.pdb"
    out_trj = run.rundir / "samples.trr"
    convert_trajectories(sel_pdb, [trj0, trj1], out_top, out_trj, selection="name CA", step=1, fit=True)

    u_cat = mda.Universe(str(out_top), str(out_trj))
    times = np.array([ts.time for ts in u_cat.trajectory])
    assert len(times) == 10
    np.testing.assert_allclose(times, np.arange(1, 11) * 0.01, atol=1e-5)
    for ts in u_cat.trajectory:
        assert np.all(np.isfinite(ts.positions))
        assert ts.has_velocities and np.all(np.isfinite(ts.velocities))

    # Case B: Also simulate a mid-frame truncated trailing record in md.trr
    trj0_trunc = run.rundir / "md_trunc.trr"
    trj0_trunc.write_bytes(trj0.read_bytes()[:-20])
    out_trj_trunc = run.rundir / "samples_trunc.trr"
    convert_trajectories(sel_pdb, [trj0_trunc, trj1], out_top, out_trj_trunc, selection="name CA", step=1, fit=True)

    u_trunc = mda.Universe(str(out_top), str(out_trj_trunc))
    times_trunc = np.array([ts.time for ts in u_trunc.trajectory])
    assert len(times_trunc) == 10
    np.testing.assert_allclose(times_trunc, np.arange(1, 11) * 0.01, atol=1e-5)
    for ts in u_trunc.trajectory:
        assert np.all(np.isfinite(ts.positions))
        assert ts.has_velocities and np.all(np.isfinite(ts.velocities))

    # Case C: Mid-frame truncation with NO overlap (reader hits truncated tail directly;
    # old MDAnalysis ChainReader silently dropped all subsequent files here).
    trj0_short_trunc = run.rundir / "md_short_trunc.trr"
    frame_bytes = trj0.stat().st_size // len(u0.trajectory)
    trj0_short_trunc.write_bytes(trj0.read_bytes()[: 4 * frame_bytes - 20])
    out_trj_short = run.rundir / "samples_short_trunc.trr"
    convert_trajectories(sel_pdb, [trj0_short_trunc, trj1], out_top, out_trj_short, selection="name CA", step=1, fit=True)

    u_short = mda.Universe(str(out_top), str(out_trj_short))
    times_short = np.array([ts.time for ts in u_short.trajectory])
    # 3 intact frames from md_short_trunc (0.01..0.03) + all 6 frames from md_1 (0.05..0.10)
    expected_short = np.array([0.01, 0.02, 0.03, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10])
    np.testing.assert_allclose(times_short, expected_short, atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])