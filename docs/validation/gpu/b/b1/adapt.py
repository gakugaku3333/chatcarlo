"""Convert each free-grid batch from deposited MeV to the gate's units."""
import numpy as np

from chatcarlo.gpu.free import Grid
from docs.validation.gpu.g5.a4u_h4_gate import GY_PER_MEV_G
from prototypes.mv_electron import analysis_p7

P7_GRID = Grid((-20., -20., 0.), .25, (160, 160, 120))
AXIS_GRID = Grid((-1., -1., 0.), 1., (2, 2, 30))
CENTER = slice(76, 84)


def p7(grid, histories):
    # Native layout is [x, y, z]. A half-open slice follows the scorer's floor rule.
    axis = grid[CENTER, CENTER, :].sum(axis=(0, 1))
    profiles = np.empty((2, 3, 160))
    for j, depth in enumerate(analysis_p7.DEPTHS):
        section = slice(4*depth-2, 4*depth+2)
        profiles[0, j] = grid[:, CENTER, section].sum(axis=(1, 2))
        profiles[1, j] = grid[CENTER, :, section].sum(axis=(0, 2))
    return {
        'axis_coarse': axis * analysis_p7.MEV_TO_GY / (histories * analysis_p7.VOLUMES['axis_coarse']),
        'profile': profiles * analysis_p7.MEV_TO_GY / (histories * analysis_p7.VOLUMES['profile']),
    }


def axis_60(grid, histories):
    return dict(axis_1cm=grid.sum(axis=(0, 1)) * GY_PER_MEV_G / histories)
