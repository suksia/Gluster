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

possible_settings = ['kspacing', 'encut', 'ediff', 'ediffg', 'nbands']

configurations_dict: dict[str, dict[float, list[Configuration]]] = {setting: None for setting in possible_settings}

for setting in possible_settings:
    configs_dict = {}

    if setting in input_yml.keys():
        if 'ntasks' in input_yml[setting].keys():
            ntasks = input_yml[setting]['ntasks']
        else:
            ntasks = 1

        if 'kpar' in input_yml[setting].keys():
            kpar = input_yml[setting]['kpar']
        else:
            kpar = 1

        if 'ncore' in input_yml[setting].keys():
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

            if type(ntasks) == list:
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
            config.write_vasp_files()

            configurations.append(config)
            configs_dict[val] = [config]

            if mixing_energy:
                for em in config.elements:
                    em_config = OrderedConfiguration(np.eye(3), {(0,0,0): em})

                    em_config.incar = deepcopy(incar)
                    em_config.create_poscar()
                    em_config.create_potcar(potcar_dir, input_yml['potcar']['names'])

                    em_config.set_dir(TOP_DIR / setting / val_str / em)
                    em_config.write_vasp_files()
                    
                    configurations.append(em_config)

dataset = Dataset(config.elements)

dataset.add_configurations(configurations)
dataset.queue_jobs()
dataset.run_jobs()


################### mixing energies ###################

convergence_data = {setting: None for setting in possible_settings}

for setting in possible_settings:
    values, energies, times = input_yml[setting]['values'], [], []

    if configurations_dict[setting] is None:
        continue

    for val in values:
        configs = configurations_dict[setting][val]

        for conf in configs:
            if conf.rank > 1:
                mix_config = conf
                break

        if mixing_energy:
            end_member_energies = {}
            
            for em in mix_config.elements:
                for conf in configs:
                    if conf.rank > 1:
                        continue
    
                    em_energy = None
    
                    if em == conf.elements[0]:
                        em_energy = conf.energy
                        break
    
                if em_energy is None:
                    raise ValueError(f"Need energy for end-member {em} for calculating mixing energy, but could not find one")
                    
                end_member_energies[em] = em_energy

            mix_config.mixing_energy = mix_config.energy

            for sp, conc in mix_config.composition.items():
                mix_config.mixing_energy -= conc*end_member_energies[sp]

            energies.append(mix_config.mixing_energy)

        else:
            energies.append(mix_config.energy)

        times.append(mix_config.outcar.get_elapsed_time())


######################## output #######################

convergence_file = open(TOP_DIR / 'convergence.out', 'a')

if mixing_energy:
    convergence_file.write(f"{'KSPACING':<20} {'ENCUT':<20} {'EDIFF':<20} {'EDIFFG':<20} {'EDIFFG':<20} {'NBANDS':<20} {'mixing energy [meV]':<20} {'time [sec]':<20}\n\n")
else:
    convergence_file.write(f"{'KSPACING':<20} {'ENCUT':<20} {'EDIFF':<20} {'EDIFFG':<20} {'EDIFFG':<20} {'NBANDS':<20} {'energy [eV]':<20} {'time [sec]':<20}\n\n")

for setting, data in convergence_data.items():
    if data is None:
        continue
    
    values, energies, time = data

    for vi, val in enumerate(values):
        if setting == 'kspacing':
            convergence_file.write(f"{val:<20.3f} {' ':20} {' ':<20} {' ':<20} {energies[vi]:<20.6f} {times[vi]:<20.2f}\n")
        elif setting == 'encut':
            convergence_file.write(f"{' ':<20} {val:<20} {' ':<20} {' ':<20} {energies[vi]:<20.6f} {times[vi]:<20.2f}\n")
        elif setting == 'ediff':
            convergence_file.write(f"{' ':<20} {' ':20} {val:<20.3f} {' ':<20} {energies[vi]:<20.6f} {times[vi]:<20.2f}\n")
        elif setting == 'ediffg':
            convergence_file.write(f"{' ':<20} {' ':20} {' ':<20} {val:<20.3f} {energies[vi]:<20.6f} {times[vi]:<20.2f}\n")
    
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