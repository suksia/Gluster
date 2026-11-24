import subprocess, time, logging
import numpy as np
from pathlib import Path
from ase import Atoms
from subprocess import Popen
from math import floor, ceil

from vasp_file import VaspIncar, VaspPoscar, VaspKpoints, VaspPotcar, VaspOutcar
from utils import is_hnf, replicate, ELEMENTS

logger = logging.getLogger('Gluster')

class Configuration:
    cids = []
    def __init__(self, H: np.ndarray, basis: dict[tuple[float], str], cid: int = None):
        if not is_hnf(H):
            raise ValueError(f"Matrix {H} is not in Hermite normal form")

        next_avail_cid = 0
        while next_avail_cid in Configuration.cids:
            next_avail_cid += 1

        self.in_cid = cid

        if cid is None:
            self.cid = next_avail_cid
        elif cid in Configuration.cids:
            self.cid = next_avail_cid
            #logger.debug(f"Configuration ID {cid} is taken. Using next available ID instead ({next_avail_cid})")
        else:
            self.cid = cid

        Configuration.cids.append(self.cid)
        
        self.ordered: bool = None
        self.basis = basis
        self.elements = list(set(self.basis.values()))
        self.rank = len(self.elements)

        self.at_composition: dict[str, int] = None
        self.composition: dict[str, float] = None
        self.a0, self.avg_a0 = 1.0, None

        self.H = H
        self.A_prim = 0.5*np.array([[1, -1, 1], [1, 1, -1], [-1, 1, 1]])
        self.B = self.A_prim @ self.H

        self.cdir: Path = None
        self.incar: VaspIncar = None
        self.kpoints: VaspKpoints = None
        self.poscar: VaspPoscar = None
        self.potcar: VaspPotcar = None
        self.outcar: VaspOutcar = None

        self.nion = len(self.basis)
        self.nelect: int = None
        self.nbands: int = None

        self.status = 0  # 0 = not run, 1 = running, 2 = finished
        self.process: Popen = None
        self.start_time: float = None
        self.process_time: float = None
        self.ntasks: int = None

        self.Atoms: Atoms = None
        self.energy: float = None # energy per atom
        self.mixing_energy: float = None
        self.expansion_energy: float = None

        self.compute_composition()
        self.set_lattice_const()

    def set_dir(self, dir_path: Path):
        self.cdir = dir_path
        self.cdir.mkdir(parents=True, exist_ok=True)

    def compute_composition(self):
        """Compute the atomic and fractional composition. Also compute the average lattice constant."""
        self.at_composition = {}
        for sp in self.basis.values():
            if sp not in self.at_composition.keys():
                self.at_composition[sp] = 1
            else:
                self.at_composition[sp] += 1

        self.composition = {}
        for sp, num in self.at_composition.items():
            self.composition[sp] = num / sum(self.at_composition.values())

        self.avg_a0 = 0.0
        for sp, conc in self.composition.items():
            self.avg_a0 += ELEMENTS[sp]['a0'] * conc

    def set_lattice_const(self, avg = True, a0 = None):
        """Replaces the lattice constant and rescales primitive and supercell lattice vectors."""
        if avg:
            if self.avg_a0 is None:
                self.compute_composition()
            a0 = self.avg_a0
        elif a0 is None:
            raise ValueError('a0 must be provided if the average lattice constant is not being used')

        self.A_prim /= self.a0
        self.B /= self.a0

        self.a0 = a0
        self.A_prim *= a0
        self.B *= a0

    def create_poscar(self):
        if self.composition is None:
            self.compute_composition()

        if self.a0 == 1.0:
            self.set_lattice_const(avg=True)

        lattice_vectors = []
        for i in range(3):
            lv = self.B[:, i]
            lattice_vectors.append(lv.tolist())

        ions: dict[str, list[tuple[float]]] = {}
        for lp, sp in self.basis.items():
            if sp not in ions.keys():
                ions[sp] = [lp]
            else:
                ions[sp].append(lp)

        self.poscar = VaspPoscar().load(from_data={
            "comment": f"Configuration {self.cid}",
            "scaling_factor": 1.0,
            "lattice_vectors": lattice_vectors,
            "coord_system": "Direct",
            "ions": ions})

    def create_potcar(self, potcar_dir: Path, potcar_names: list[str] = None):
        if self.poscar is None:
            raise RuntimeError("POSCAR must exist in order to create POTCAR so that the ion order is correct")

        if potcar_names is None:
            names_in_poscar = list(self.poscar.ions.keys())
        else:
            names_in_poscar = []
            for sp in self.poscar.ions.keys():
                for nm in potcar_names:
                    if sp in nm:
                        names_in_poscar.append(nm)
                        break
        
        self.potcar = VaspPotcar().load(potcar_dir, names_in_poscar)

    def set_vasp_files(self, incar: VaspIncar = None, kpoints: VaspKpoints = None, poscar: VaspPoscar = None, potcar: VaspPotcar = None):
        if incar:
            self.incar = incar

        if kpoints:
            self.kpoints = kpoints

        if poscar:
            self.poscar = poscar

        if potcar:
            self.potcar = potcar

    def write_vasp_files(self, write_dir: Path = None):
        if write_dir is None:
            write_dir = self.cdir

        if not write_dir.exists():
            raise FileNotFoundError(f"[{write_dir}] Directory not found")
        
        if self.incar is not None:
            self.incar.write(write_dir / 'INCAR')

        if self.poscar is not None:
            self.poscar.write(write_dir / 'POSCAR')

        if self.kpoints is not None:
            self.kpoints.write(write_dir / 'KPOINTS')

        if self.potcar is not None:
            self.potcar.write(write_dir / 'POTCAR')
    
    def get_energy(self):
        """Attempts to obtain energy for cluster expansion from energy.out file."""
        if self.cdir is None:
            return False

        energy_path = self.cdir / 'energy.out'
        if energy_path.exists():
            with open(energy_path, 'r') as f:
                self.energy = float(f.readline().strip())
        else:
            success = False

        return success

    def get_nelect(self):
        if self.potcar is None:
            raise RuntimeError(f"Tried to compute number of electrons, but POTCAR does not exist")
        
        zval_mapping = self.potcar.zval

        self.nelect = 0
        for sp, num in self.at_composition.items():
            self.nelect += zval_mapping[sp]*num

    def get_nbands(self, nion_scale_factor: float, nion_min: int):
        """Follows same process as VASP for computing NBANDS, but user can change the number of bands per ion and its minimum."""
        if self.nelect is None:
            self.get_nelect()

        # not sure how VASP implements nint() and int()
        nbands_left = 0.5*round(self.nelect+2) + max(nion_scale_factor*self.nion, nion_min)
        nbands_right = round(0.6*self.nelect)
        self.nbands = ceil(max(nbands_left, nbands_right))       

    def create_Atoms(self):
        cell = []
        for i in range(3):
            lv = self.B[:, i]
            cell.append(lv.tolist())

        self.Atoms = Atoms(symbols=list(self.basis.values()), scaled_positions=list(self.basis.keys()), cell=cell, pbc=True)

    def run_vasp(self):
        self.outfile = open(self.cdir / 'vasp_std.out', 'w')
        vasp_cmd = ['srun', f'--ntasks={self.ntasks}', '--export=ALL', 'vasp_std']
        self.process = subprocess.Popen(vasp_cmd, cwd=self.cdir, stdout=self.outfile, stderr=subprocess.STDOUT)
        self.status = 1
        self.start_time = time.perf_counter()

    def poll_process(self):
        # process can not be polled
        if self.status < 1 or self.process is None:
            return
        
        poll = self.process.poll()
        if poll == 0:
            self.status = 2
            outcar = VaspOutcar().load(from_path = self.cdir / 'OUTCAR')
            self.energy = outcar.get_energy() / self.nion

            with open(self.cdir / 'energy.out', 'w') as f:
                f.write(f'{self.energy:4.10f}')

            self.process_time = time.perf_counter() - self.start_time
            self.outfile.write(f'Total wall time: {floor(self.process_time/3600)}hrs {floor((self.process_time/60)%60)}min {round((self.process_time%60))}sec')
            self.outfile.close()


class OrderedConfiguration(Configuration):
    def __init__(self, H: np.ndarray, basis: dict[tuple[float], str], cid: int = None):
        if len(basis) != int(np.rint(np.linalg.det(H))):
            raise ValueError(f"Number of points in basis ({len(basis)}) does not match determinant of {H}")

        super().__init__(H, basis, cid=cid)

        self.supercell = None
        self.ordered = True
        self.create_Atoms()

    def map_to_supercell(self, size: int):
        """Replicates the conventional supercell and maps the basis onto it."""
        A_conv = self.a0*np.eye(3)
        f_conv_basis = [np.array([0, 0, 0]), np.array([0.5, 0.5, 0.5])]
        size = tuple([size]*3)

        supercell_positions = replicate(A_conv, f_conv_basis, size)
        supercell_map: dict[tuple[float], str] = {}

        for r_super in supercell_positions:
            f_enum_basis = np.round(np.linalg.inv(self.B) @ r_super, 8) % 1.0

            bp_found = False
            for bp, sp in self.basis.items():
                if np.allclose(f_enum_basis, bp):
                    bp_found = bp
                    break

            if bp_found is False:
                raise ValueError(f"[{self.cid}] Could not match supercell position r={r_super} with any basis point. Please investigate")
            else:
                supercell_map[r_super] = sp

        return supercell_map

class DisorderedConfiguration(Configuration):
    def __init__(self, basis: dict[tuple[float], str], size: int, cid: int = None):
        super().__init__(np.eye(3), basis, cid=cid)

        self.size = size
        self.B = self.size*self.a0*np.eye(3)
        self.ordered = False
        self.create_Atoms()


def compare_configurations(config1: Configuration, config2: Configuration):
    """Compare the HNF matrices and basis between two configurations."""
    if config1.ordered != config2.ordered:
        return False

    same_H = False

    if np.all(config1.H == config2.H):
        same_H = True

    same_basis = False

    # same number of atoms in basis
    if len(config1.basis) == len(config2.basis):
        basis_compare = []

        # compare positions and decorations
        for pos_1, dec_1 in config1.basis.items():
            pos_1 = np.array(pos_1)

            # look for position in the other basis
            for pos_2, dec_2 in config2.basis.items():
                pos_2 = np.array(pos_2)

                # if position found, compare decorations
                if np.allclose(pos_1, pos_2):
                    if dec_1 == dec_2:
                        basis_compare.append(True)
                    else:
                        basis_compare.append(False)

        same_basis = all(basis_compare)
                       
    if same_H and same_basis:
        return True
    else:
        return False