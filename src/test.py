from utils import get_czi_file_paths

from pylibCZIrw import czi as pyczi
from pylibCZIrw.czi import ReaderFileInputTypes, CacheOptions, CacheType
import json
import timeit
from matplotlib import pyplot as plt
import matplotlib.cm as cm
import numpy as np
import os, sys
from tqdm import tqdm
from tqdm.contrib import itertools as it
from matplotlib.patches import Rectangle
from IPython.display import display, JSON



if __name__ == "__main__":

    path_data = '../data/tmf_5_11_26'
    czi_paths = get_czi_file_paths(path_data)

    print(czi_paths[10])

    # Look at a single patch from a single CZI file
    with pyczi.open_czi(czi_paths[10]) as czidoc:

        patch = czidoc.read(zoom=0.1)
        plt.imshow(patch)
        plt.show()