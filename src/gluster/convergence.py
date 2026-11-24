import argparse, logging, sys, yaml, os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from copy import deepcopy

from configuration import Configuration, OrderedConfiguration, DisorderedConfiguration
from vasp_file import VaspIncar
from dataset import Dataset

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG, format='[%(asctime)s] %(message)s', datefmt='%m/%d/%Y %H:%M:%S')
logger = logging.getLogger('Gluster')

logging.getLogger("matplotlib").setLevel(logging.FATAL)

try:
    NTASKS = int(os.environ['SLURM_NTASKS'])
except:
    NTASKS = 1


######################## input ########################

parser = argparse.ArgumentParser()
parser.add_argument('input', type=str, help='Path to input file')
args = parser.parse_args()

input_fp = Path(args.input).resolve()

if not input_fp.exists():
    raise FileNotFoundError(f"[{input_fp}] File could not be found")

with open(input_fp, 'r') as f:
    input_yml: dict = yaml.safe_load(f)

with open(input_fp, 'r') as f:
    input_yml_lines = f.readlines()

logger.debug(f'Loaded input file {input_fp}')


################## project directory ##################

TOP_DIR: Path = Path(input_yml['dir']) / input_yml['name']

if TOP_DIR.parent.exists() is False:
    raise ValueError(f'Directory {TOP_DIR.parent} does not exist')

TOP_DIR.mkdir(exist_ok=True)

with open(TOP_DIR / 'last_input.yaml', 'w') as f:
    f.writelines(input_yml_lines)

logger.debug(f'Created benchmark directory at {TOP_DIR.as_posix()}')


####################### run vasp ######################

configurations: list[Configuration] = []

if 'mixing_energy' not in input_yml.keys():
    mixing_energy = False
else:
    mixing_energy: bool = input_yml['mixing_energy']

    if type(mixing_energy) != bool:
        raise ValueError('Mixing energy must true or false')

if 'config' not in input_yml.keys():
    raise KeyError('Missing config section in input file')
else:
    config_data: dict = input_yml['config']

positions = [tuple(pos) for pos in config_data['basis']['positions']]
species = config_data['basis']['species']
basis = dict(zip(positions, species))

if 'ordered' not in config_data.keys():
    raise KeyError('Missing ordered parameter in config section')
else:
    ordered: bool = config_data['ordered']

    if type(ordered) != bool:
        raise ValueError('Ordered parameter in config section must be true or false')

if ordered:
    H = np.array(config_data['H'])
else:
    size = config_data['size']

for setting in ['kspacing', 'encut', 'ediff', 'ediffg', 'nbands']:
    if setting in input_yml.keys():

        if 'ntasks' in input_yml.keys():
            ntasks = input_yml[setting]['ntasks']
        else:
            ntasks = 1

        if 'kpar' in input_yml.keys():
            kpar = input_yml[setting]['kpar']
        else:
            kpar = 1

        if 'ncore' in input_yml.keys():
            ncore = input_yml[setting]['ncore']
        else:
            ncore = 1

        for vi, val in enumerate(input_yml[setting]['values']):
            if val < 0:
                val_str = 'neg' + str(val)[1:]
            else:
                val_str = str(val)

            if ordered:
                config = OrderedConfiguration(H, basis)
            else:
                config = DisorderedConfiguration(basis, size)

            incar = VaspIncar().load(from_string=input_yml['incar'])
            incar.update_setting(setting.upper(), val)

            if 'potcar_dir' in input_yml['potcar'].keys():
                potcar_dir = Path(input_yml['potcar']['dirpath'])
            else:
                potcar_dir = Path('/storage/group/xvw5285/default/atomistic_pkgs/potpaw_PBE.54/')

            if type(kpar) == list:
                ntasks_val = ntasks[vi]
            else:
                ntasks_val = ntasks

            if type(kpar) == list:
                kpar_val = kpar[vi]
            else:
                kpar_val = kpar

            if type(ncore) == list:
                ncore_val = ncore[vi]
            else:
                ncore_val = ncore

            incar.update_setting('KPAR', kpar_val)
            incar.update_setting('NCORE', ncore_val)
            config.ntasks = ntasks_val

            config.incar = incar
            config.create_poscar()
            config.create_potcar(potcar_dir, input_yml['potcar']['names'])

            config.set_dir(TOP_DIR / setting / val_str / 'mix')
            configurations.append(config)

            if mixing_energy:
                for em in config.elements:
                    em_config = OrderedConfiguration(np.eye(3), {(0,0,0): em})
                    em_config.set_dir(TOP_DIR / setting / val_str / em)

                    em_config.incar = deepcopy(incar)
                    em_config.create_poscar()
                    em_config.create_potcar(potcar_dir, input_yml['potcar']['names'])
                    
                    configurations.append(em_config)

dataset = Dataset(config.elements)

dataset.add_configurations(configurations)
dataset.queue_jobs()
dataset.run_jobs()


######################## output #######################

"""
convergence_path = TOP_DIR / 'convergence.out'

if not convergence_path.exists():
    convergence_file = open(convergence_path, 'w')

    convergence_file.write(input_yml['name'] + '\n\n')
    convergence_file.write(f"{'ID':<10} {'KPOINTS':<10} {'ENCUT':<10} {'EDIFF':<10} {'EDIFFG':<10} {'energy [eV]':<10} {'time [sec]':<10}\n")
else:
    convergence_file = open(convergence_path, 'a')
    convergence_file.write('\n')

for setting, setting_dict in studies.items():
    if setting_dict is None:
        continue

    values, energies, times = [], [], []

    for calc, val in zip(setting_dict['calculations'], setting_dict['values']):
        calc: Calculation = calc

        if setting == 'kpoints':
            val = f"{val[0]}x{val[1]}x{val[1]}"

        values.append(val)
        energies.append(calc.energy)
        times.append(calc.elapsed_time)

        if setting == 'kpoints':
            convergence_file.write(f"{calc.cid:<10} {val:<10} {' ':10} {' ':<10} {' ':<10} {calc.energy:<10.2f} {calc.elapsed_time:<10.2f}\n")
        elif setting == 'encut':
            convergence_file.write(f"{calc.cid:<10} {' ':<10} {val:<10} {' ':<10} {' ':<10} {calc.energy:<10.2f} {calc.elapsed_time:<10.2f}\n")
        elif setting == 'ediff':
            convergence_file.write(f"{calc.cid:<10} {' ':<10} {' ':10} {val:<10.2f} {' ':<10} {calc.energy:<10.2f} {calc.elapsed_time:<10.2f}\n")
        elif setting == 'ediffg':
            convergence_file.write(f"{calc.cid:<10} {' ':<10} {' ':10} {' ':<10} {val:<10.2f} {calc.energy:<10.2f} {calc.elapsed_time:<10.2f}\n")
    
    convergence_file.close()

    fig, ax1 = plt.subplots(figsize=(8,6))

    ax1.plot(values, energies, label='Energy')
    ax1.set_xlabel(setting.upper())
    ax1.set_ylabel('Energy [eV]')
    
    ax2 = ax1.twinx()
    ax2.plot(values, times, '--', color='tab:orange')
    ax2.set_ylabel('Elapsed time [sec]')

    ax1.legend()
    ax1.set_title(f"{setting.upper()} Convergence Study")
    
    fig.savefig(TOP_DIR / f"{setting}.png", bbox_inches='tight')
"""