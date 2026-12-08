import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from math import cos, sin, pi
import logging
import plotly.graph_objects as go

from dataset import Dataset
from configuration import Configuration
from utils import alloy_string

logging.getLogger("matplotlib").setLevel(logging.FATAL)


def plot_binary_mesh(write_path: Path, elements: list[str], compositions: dict[tuple[float], int]):
    x, multiplicity = [], []
    for comp, mult in compositions.items():
        x.append(comp[0])
        multiplicity.append(mult)

    fig, ax = plt.subplots(figsize=(8, 2))

    map = ax.scatter(x, [0]*len(x), c=multiplicity, cmap='plasma', zorder=3)

    ax.hlines(0, 0, 1, color='black', lw=1)
    ax.plot([0,1], [0,0], 'ko')
    
    ax.set_xticks([0.1*i for i in range(0, 11)])
    ax.set_xlim([-0.05,1.05])
    ax.tick_params(axis='x', length=8)
    ax.set_xlabel(f'$x({elements[0]})$')
    ax.set_yticks([])

    ax.spines['left'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['bottom'].set_position(("data", 0))
    ax.spines['bottom'].set_bounds(0,1)

    cbar = fig.colorbar(map, orientation='horizontal', fraction=0.1, aspect=20, pad=0.2)   
    cbar.set_ticks(np.linspace(min(multiplicity), max(multiplicity), 4, dtype=int))
    cbar.set_label("Multiplicity")

    al_str = alloy_string(elements)
    ax.set_title(f'{al_str} Mesh')

    if not write_path.parent.exists():
        raise FileNotFoundError(f"[{write_path.parent}] Directory does not exist")
    fig.savefig(write_path, bbox_inches='tight')

def plot_ternary_mesh(write_path: Path, elements: list[str], compositions: dict[tuple[float], int]):
    xs, ys, multiplicity = [], [], []
    for comp, mult in compositions.items():
        xs.append(comp[0]*cos(7*pi/6) + comp[1]*cos(pi/2) + comp[2]*cos(11*pi/6))
        ys.append(comp[0]*sin(7*pi/6) + comp[1]*sin(pi/2) + comp[2]*sin(11*pi/6))
        multiplicity.append(mult)

    fig, ax = plt.subplots(figsize=(6,6))

    ax.spines[:].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])

    angles = [7*pi/6, pi/2, 11*pi/6]
    colors = ['blue', 'darkgreen', 'darkred']
    offsets = [(-0.15, -0.08),  (-0.07, 0.07),  (0.05, -0.08)]

    for i, el in enumerate(elements):
        xc, yc = cos(angles[i]), sin(angles[i])
        ax.plot([0, xc], [0, yc], linewidth=2.5, color=colors[i])
        ax.text(xc+offsets[i][0], yc+offsets[i][1], el, color=colors[i], size=15)

    ax.plot([cos(7*pi/6), cos(pi/2)], [sin(7*pi/6), sin(pi/2)], linewidth=2.5, color='black')
    ax.plot([cos(7*pi/6), cos(11*pi/6)], [sin(7*pi/6), sin(11*pi/6)], linewidth=2.5, color='black')
    ax.plot([cos(pi/2), cos(11*pi/6)], [sin(pi/2), sin(11*pi/6)], linewidth=2.5, color='black')

    map = ax.scatter(xs, ys, c=multiplicity, cmap='plasma', s=40, zorder=2)

    cbar = fig.colorbar(map, orientation='horizontal', fraction=0.033, aspect=20, pad=0.1)
    cbar.set_ticks(np.linspace(min(multiplicity), max(multiplicity), 4, dtype=int))
    cbar.ax.tick_params(labelsize=13)
    cbar.set_label("Multiplicity", fontsize=14)

    ax.set_aspect('equal')
    
    al_str = alloy_string(elements)
    ax.set_title(f'{al_str} Mesh', pad=35, fontsize=16)

    if not write_path.parent.exists():
        raise FileNotFoundError(f"[{write_path.parent}] Directory does not exist")
    fig.savefig(write_path, bbox_inches='tight')

def plot_mesh(write_path: Path, elements: list[str], compositions: dict[tuple[float], list[int]] = None, configurations: list[Configuration] = None):
    if compositions is not None:
        compositions = {comp: len(ls) for comp, ls in compositions.items()}

    elif configurations is not None:
        compositions = {}

        for config in configurations:
            comp = []

            for el in elements:
                if el not in config.composition.keys():
                    comp.append(0.0)
                else:
                    comp.append(config.composition[el])
            
            comp = tuple(comp)

            if comp not in compositions.keys():
                compositions[comp] = 1
            else:
                compositions[comp] += 1

    if len(elements) == 2:
        plot_binary_mesh(write_path, elements, compositions)

    elif len(elements) == 3:
        plot_ternary_mesh(write_path, elements, compositions)


def plot_binary_mixing_energy(write_path: Path, elements: tuple[str], dataset: Dataset, color_disordered=False):
    x_element = elements[0]
    all_str = alloy_string(elements)

    x, x_pred = [], []
    y, y_pred = [], []
    cd, cd_pred = [], []

    x_ord, x_dis = [], []
    y_ord, y_dis = [], []
    cd_ord, cd_dis = [], []

    for conf in dataset.configurations:
        skip = False

        if conf.rank != 2:
            skip = True

        for el in elements:
            if el not in conf.elements:
                skip = True
                break

        if skip:
            continue

        if conf.ordered:
            H = np.astype(conf.H, np.int8)
            H = str(H.tolist())
        else:
            H = 'disordered'

        if conf.mixing_energy:
            x.append(conf.composition[x_element])
            y.append(conf.mixing_energy*1000)
            cd.append([conf.cid, 1-conf.composition[x_element], H])

        if conf.expansion_energy:
            x_pred.append(conf.composition[x_element])
            y_pred.append(conf.expansion_energy*1000)
            cd_pred.append([conf.cid, 1-conf.composition[x_element], H])

        if color_disordered:
            if conf.ordered:
                x_ord.append(conf.composition[x_element])
                y_ord.append(conf.expansion_energy*1000)
                cd_ord.append([conf.cid, 1-conf.composition[x_element], H])
            else:
                x_dis.append(conf.composition[x_element])
                y_dis.append(conf.expansion_energy*1000)
                cd_dis.append([conf.cid, 1-conf.composition[x_element], H])

    fig  = go.Figure()

    if not color_disordered:
        if len(y):
            fig.add_trace(go.Scatter(
                x=x, 
                y=y,
                name='DFT',
                customdata=cd,
                hovertemplate="CID=%{customdata[0]}<br>" + f"{elements[0]}" + "=%{x:.2f}, " + f"{elements[1]}" + "=%{customdata[1]:.2f}<br>" + "emix=%{y:.4f}<br>" + "H=%{customdata[2]}<br>",
                mode='markers',
                marker=dict(symbol='circle', size=8, color='blue')))

        if len(y_pred):
            fig.add_trace(go.Scatter(
                x=x_pred,
                y=y_pred,
                name='CE',
                customdata=cd_pred,
                hovertemplate="CID=%{customdata[0]}<br>" + f"{elements[0]}" + "=%{x:.2f}, " + f"{elements[1]}" + "=%{customdata[1]:.2f}<br>" + "emix=%{y:.4f}<br>" + "H=%{customdata[2]}<br>",
                mode='markers',
                marker=dict(symbol='cross', size=8, color='orange')))
    else:
        fig.add_trace(go.Scatter(
            x=x_ord, 
            y=y_ord,
            name='Ordered',
            customdata=cd_ord,
            hovertemplate="CID=%{customdata[0]}<br>" + f"{elements[0]}" + "=%{x:.2f}, " + f"{elements[1]}" + "=%{customdata[1]:.2f}<br>" + "emix=%{y:.4f}<br>" + "H=%{customdata[2]}<br>",
            mode='markers',
            marker=dict(symbol='circle', size=8, color='ForestGreen')))

        fig.add_trace(go.Scatter(
            x=x_dis, 
            y=y_dis,
            name='Disordered',
            customdata=cd_dis,
            hovertemplate="CID=%{customdata[0]}<br>" + f"{elements[0]}" + "=%{x:.2f}, " + f"{elements[1]}" + "=%{customdata[1]:.2f}<br>" + "emix=%{y:.4f}<br>" + "H=%{customdata[2]}<br>",
            mode='markers',
            marker=dict(symbol='cross', size=8, color='DarkOrchid')))

    fig.add_hline(y=0, line_width=3, line_color='black', line_dash='solid')

    fig.update_xaxes(title_text=f"x({x_element})", range=[0,1])
    fig.update_yaxes(title_text="Mixing Energy [meV]")
    fig.update_layout(title=f"{all_str} Mixing Energy")

    fig.write_html(write_path.parent / (write_path.stem + '.html'))

    fig, ax = plt.subplots()

    if not color_disordered:
        if len(y):
            ax.scatter(x, y, label='DFT', color='tab:blue')
        if len(y_pred):
            ax.scatter(x_pred, y_pred, marker='x', label='CE', color='tab:orange')
    else:
        ax.scatter(x_ord, y_ord, label='Ordered', color='tab:green')
        ax.scatter(x_dis, y_dis, marker='x', label='Disordered', color='tab:purple')
    
    ax.set_xlim([0,1])
    ax.axhline(color='black', lw=3)
    ax.set_xlabel(f"x({x_element})")
    ax.set_ylabel(f"Mixing Energy [meV]")
    ax.set_title(f"{all_str} Mixing Energy")
    ax.grid('True')
    ax.legend()

    fig.savefig(write_path.parent / (write_path.stem + '.png'), bbox_inches='tight')

def plot_ternary_mixing_energy(write_path: Path, elements: tuple[str], dataset: Dataset, color_disordered=False):
    all_str = alloy_string(elements)
    
    x, x_pred = [], []
    y, y_pred = [], []
    z, z_pred = [], []
    cd, cd_pred = [], []

    x_ord, x_dis = [], []
    y_ord, y_dis = [], []
    z_ord, z_dis = [], []
    cd_ord, cd_dis = [], []

    for conf in dataset.configurations:
        skip = False

        if conf.rank > 3:
            skip = True

        for el in conf.elements:
            if el not in elements:
                skip = True
                break

        if skip:
            continue

        if conf.ordered:
            H = np.astype(conf.H, np.int8)
            H = str(H.tolist())
        else:
            H = 'disordered'

        comp = []

        for el in elements:
            if el in conf.elements:
                comp.append(conf.composition[el])
            else:
                comp.append(0.0)

        x_coord = comp[0]*cos(7*pi/6) + comp[1]*cos(pi/2) + comp[2]*cos(11*pi/6)
        y_coord = comp[0]*sin(7*pi/6) + comp[1]*sin(pi/2) + comp[2]*sin(11*pi/6)

        if conf.mixing_energy:
            x.append(x_coord)
            y.append(y_coord)
            z.append(conf.mixing_energy*1000)
            cd.append([conf.cid, comp[0], comp[1], comp[2], H])

        if conf.expansion_energy:
            x_pred.append(x_coord)
            y_pred.append(y_coord)
            z_pred.append(conf.expansion_energy*1000)
            cd_pred.append([conf.cid, comp[0], comp[1], comp[2], H])

        if color_disordered:
            if conf.ordered:
                x_ord.append(x_coord)
                y_ord.append(y_coord)
                z_ord.append(conf.expansion_energy*1000)
                cd_ord.append([conf.cid, comp[0], comp[1], comp[2], H])
            else:
                x_dis.append(x_coord)
                y_dis.append(y_coord)
                z_dis.append(conf.expansion_energy*1000)
                cd_dis.append([conf.cid, comp[0], comp[1], comp[2], H])

    fig = go.Figure()

    if not color_disordered:
        if len(z):
            fig.add_trace(go.Scatter3d(
                x=x,
                y=y,
                z=z,
                name='DFT',
                customdata=cd,
                hovertemplate="CID=%{customdata[0]}<br>" + f"{elements[0]}" + "=%{customdata[1]:.2f}, " + f"{elements[1]}" + "=%{customdata[2]:.2f}, " + f"{elements[2]}" + "=%{customdata[3]:.2f}<br>" + "emix=%{z:.4f}<br>" + "H=%{customdata[4]}<br>",
                mode='markers',
                marker=dict(symbol='circle', size=4, color='blue')))

        if len(z_pred):
            fig.add_trace(go.Scatter3d(
                x=x_pred,
                y=y_pred,
                z=z_pred,
                name='CE',
                customdata=cd_pred,
                hovertemplate="CID=%{customdata[0]}<br>" + f"{elements[0]}" + "=%{customdata[1]:.2f}, " + f"{elements[1]}" + "=%{customdata[2]:.2f}, " + f"{elements[2]}" + "=%{customdata[3]:.2f}<br>" + "emix=%{z:.4f}<br>" + "H=%{customdata[4]}<br>",
                mode='markers',
                marker=dict(symbol='cross', size=4, color='orange')))
    else:        
        fig.add_trace(go.Scatter3d(
            x=x_ord, 
            y=y_ord,
            z=z_ord,
            name='Ordered',
            customdata=cd_ord,
            hovertemplate="CID=%{customdata[0]}<br>" + f"{elements[0]}" + "=%{x:.2f}, " + f"{elements[1]}" + "=%{customdata[1]:.2f}<br>" + "emix=%{y:.4f}<br>" + "H=%{customdata[2]}<br>",
            mode='markers',
            marker=dict(symbol='circle', size=4, color='ForestGreen')))

        fig.add_trace(go.Scatter3d(
            x=x_dis, 
            y=y_dis,
            z=z_dis,
            name='Disordered',
            customdata=cd_dis,
            hovertemplate="CID=%{customdata[0]}<br>" + f"{elements[0]}" + "=%{x:.2f}, " + f"{elements[1]}" + "=%{customdata[1]:.2f}<br>" + "emix=%{y:.4f}<br>" + "H=%{customdata[2]}<br>",
            mode='markers',
            marker=dict(symbol='cross', size=8, color='DarkOrchid')))

    if len(z):
        if len(z_pred):
            lz = 1.1*min(min(z), min(z_pred))
        else:
            lz = 1.1*min(z)
    elif len(z_pred):
        lz = 1.1*min(z_pred)

    fig.add_trace(go.Scatter3d(
        x=[cos(7*pi/6), cos(pi/2), cos(11*pi/6), cos(7*pi/6)],
        y=[sin(7*pi/6), sin(pi/2), sin(11*pi/6), sin(7*pi/6)],
        z=[lz, lz, lz, lz],
        mode='lines',
        line=dict(color='black', width=4),
        showlegend=False,
        hoverinfo='skip'))

    fig.add_trace(go.Scatter3d(
        x=[cos(7*pi/6), cos(pi/2), cos(11*pi/6)],
        y=[sin(7*pi/6), sin(pi/2), sin(11*pi/6)],
        z=[lz, lz, lz],
        mode='markers+text',
        line=dict(color=['Gray', 'Blue', 'Red'], width=4),
        showlegend=False,
        text=['W', 'Mo', 'V'],
        textposition='top center',
        hoverinfo='skip'))

    fig.add_trace(go.Surface(
        x=[-0.9, 0.9],
        y=[-0.54, 1.04],
        z=[[0, 0], [0,0]],
        colorscale=[[0, 'black'], [1, 'black']],
        opacity=0.2,
        showscale=False,
        hoverinfo='skip'))

    fig.update_layout(
        scene=dict(
            xaxis=dict(
                title='',
                showticklabels=False,
                ticks='',
                showgrid=False,
                zeroline=False),
            yaxis=dict(
                title='',
                showticklabels=False,
                ticks='',
                showgrid=False,
                zeroline=False),
            zaxis=dict(
                title='Mixing Energy [meV/atom]')),
        title=f"{all_str} Mixing Energy")
    
    fig.write_html(write_path.parent / (write_path.stem + '.html'))

    fig = go.Figure()

    ch_points = dataset.compute_convex_hull(energy_type='dft')
    fig.add_trace(go.Surface(ch_points))

def plot_mixing_energy(write_path: Path, elements: tuple[str], dataset: Dataset, color_disordered=False):
    if len(elements) == 2:
        plot_binary_mixing_energy(write_path, elements, dataset, color_disordered=color_disordered)

    elif len(elements) == 3:
        plot_ternary_mixing_energy(write_path, elements, dataset, color_disordered=color_disordered)

def write_mixing_energy(write_path: Path, elements: tuple[str], dataset: Dataset):
    with open(write_path, 'w') as f:
        if dataset.end_member_energies is not None:
            f.write("End Member Energies [eV]\n\n")

            for el in elements:
                for em, engy in dataset.end_member_energies.items():
                    if el == em:
                        f.write(f"{em} = {engy:2.5f}\n")
                        break

            f.write('\n')

        f.write('Mixing Energies [eV]\n\n')

        for conf in dataset.configurations:
            f.write(f"{conf.cid}\n")

            comp_line = ""
            for el, conc in conf.composition.items():
                comp_line += f"{el}={conc:1.3f}  "
            f.write(comp_line[:-2] + '\n')

            if conf.energy:
                f.write(f"E/N  {conf.energy:2.8f}\n")
            else:
                f.write(f"E/N \n") 
                
            if conf.mixing_energy:
                f.write(f"emix  {conf.mixing_energy:2.8f}\n")
            else:
                f.write(f"emix \n") 

            if conf.expansion_energy:
                f.write(f"pred {conf.expansion_energy:1.6f}\n")
            else:
                f.write(f"pred \n")
            f.write('\n')


def write_xyz(write_path: Path, mapping: dict[tuple[float], str]):
    with open(write_path, 'w') as f:
        f.write(f"{len(mapping)}\n\n")

        for r, sp in mapping.items():
            f.write(f"{sp:<2}  {r[0]:3<8f}  {r[1]:3<8f}  {r[2]:3<8f}\n")