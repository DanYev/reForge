"""
Test Suite for reforge.mdsystem.gmxmd Package and gmx_md Workflow
=====================================
"""

from pathlib import Path
import pytest
import shutil
import sys
import time
from reforge.mdsystem.gmxmd import GmxSystem, GmxRun

# Add the project root to Python path to find workflows
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
from workflows import gmx_md
from workflows.gmx_md import INPDB  # Import the constant

# Create a gmxSystem instance for testing.
sysdir = 'tests'
sysname = 'gmx_sys'
runname = 'gmx_run'
mdsys = GmxSystem(sysdir, sysname)
mdrun = GmxRun(sysdir, sysname, runname)
in_pdb = Path('workflows').resolve() / 'structures' / 'dsRNA.pdb'


def _safe_rmtree(path):
    if not path.exists():
        return
    for _ in range(3):
        try:
            shutil.rmtree(path)
            return
        except OSError:
            time.sleep(0.2)
    shutil.rmtree(path, ignore_errors=True)


@pytest.fixture(scope="module", autouse=True)
def cleanup_test_files():
    """Setup and cleanup test files"""
    _safe_rmtree(mdsys.root)
    yield mdsys  # This runs the tests
    _safe_rmtree(mdsys.root) # Cleanup - only runs if tests complete successfully

def test_prepare_files():
    mdsys.prepare_files()
    shutil.copy(in_pdb, mdsys.root / INPDB)

def test_sort_input_pdb():
    mdsys.sort_input_pdb(in_pdb)
    assert (mdsys.root / "inpdb.pdb").exists()

def test_gmx():
    mdsys.gmx('')

def test_clean_pdb_gmx():
    mdsys.clean_pdb_gmx(mdsys.root / "inpdb.pdb", clinput='6\n7\n', ignh='yes')

def test_split_chains():
    mdsys.split_chains()
    assert (mdsys.nucdir / "entity_01_A.pdb").exists()
    assert (mdsys.nucdir / "entity_02_B.pdb").exists()

def test_clean_chains_gmx():
    mdsys.clean_chains_gmx(clinput='6\n7\n', ignh='yes')
    assert (mdsys.nucdir / "entity_01_A.pdb").exists()
    assert (mdsys.nucdir / "entity_02_B.pdb").exists()

def test_setup_martini():
    gmx_md.setup_martini(sysdir, sysname)
    top_path = mdsys.root / "system.top"
    pdb_path = mdsys.root / "system.pdb"
    assert top_path.exists()
    assert pdb_path.exists()

def test_md_npt():
    gmx_md.md_npt(sysdir, sysname, runname, nsteps=10000)
    md_path = mdrun.rundir / "md.xtc"
    assert md_path.exists()

def test_extend():
    gmx_md.extend(sysdir, sysname, runname, nsteps=10000)

def test_trjconv():
    gmx_md.trjconv(sysdir, sysname, runname)
    trj_path = mdrun.rundir / "samples.xtc"
    assert trj_path.exists()

if __name__ == "__main__":
    pytest.main([__file__, "-v"])