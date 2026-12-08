import numpy as np
import pickle
import os


def save_to_pickle(data, filename):
    """Save given data to a pickle file if it is not None."""
    if data is not None:
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        print(f"Saved data to {filename}")
    else:
        print(f"Warning: No data to save in {filename}")

def load_from_pickle(filename):
    """Load data from a pickle file, handling errors gracefully."""
    try:
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        print(f"Loaded data from {filename}")
        return data
    except FileNotFoundError:
        print(f"Error: File not found - {filename}")
    except pickle.UnpicklingError:
        print(f"Error: Could not unpickle data from {filename}")
    return None

def save_pops_to_pickle(pops_object, pops_file):
    """Save the sim.net.pops object to a pickle file."""
    save_to_pickle(pops_object, pops_file)


def load_pops_from_pickle(pops_file):
    """Load the sim.net.pops object from a pickle file."""
    return load_from_pickle(pops_file)

def save_celldata_to_pickle(sim_cells, celldata_file):
    # To save cell data
    cells = {}
    for cell in sim_cells:
        c = cell.tags
        # To ignore thalamic cells, uncomment below upon running simulation
        # if c['pop'] == 'TC' or c['pop'] == 'HTC' or c['pop'] == 'IRE' or c['pop'] == 'IREM' or c['pop'] == 'TCM' or c[
        #     'pop'] == 'TI' or c['pop'] == 'cochlea' or c['pop'].count('stim') > 0:
        #     continue
        c['segCoords'] = cell._segCoords
        cells[cell.gid] = c

    save_to_pickle(cells, celldata_file)
