import argparse, logging, sys, yaml
from pathlib import Path
import numpy as np

from configuration import OrderedConfiguration, DisorderedConfiguration
from output import write_xyz

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG, format='[%(asctime)s] %(message)s', datefmt='%m/%d/%Y %H:%M:%S')
logger = logging.getLogger('Gluster')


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


#################### configurations ###################

configs_dir = TOP_DIR / 'configurations'
configs_dir.mkdir(exist_ok=True)

configs_section: dict = input_yml['configurations']
configs = []

if 'xyz_size' in input_yml.keys():
    xyz_size = input_yml['xyz_size']
else:
    xyz_size = 10 

for cid, config_dict in configs_section.items():
    config_dir = configs_dir / str(cid)
    config_dir.mkdir(exist_ok=True)

    positions = [tuple(pos) for pos in config_dict['basis']['positions']]
    species = config_dict['basis']['species']
    basis = dict(zip(positions, species))

    if config_dict['ordered']:
        H = np.array(config_dict['H'])
        config = OrderedConfiguration(H, basis, cid=cid)

        config.supercell = config.map_to_supercell(xyz_size)
        write_xyz(config_dir / 'supercell.xyz', config.supercell)  
    else:
        size = config_dict['size']
        config = DisorderedConfiguration(basis, size, cid=cid)

    config.create_poscar()
    config.write_vasp_files(config_dir)

    basis_cart = {}
    for pos, el in config.basis.items():
        pos_cart = config.B @ np.array(pos)
        pos_cart = tuple(pos_cart.tolist())
        basis_cart[pos_cart] = el

    write_xyz(config_dir / 'basis.xyz', basis_cart)

    logger.debug(f'Wrote POSCAR and XYZ files for config {cid}')