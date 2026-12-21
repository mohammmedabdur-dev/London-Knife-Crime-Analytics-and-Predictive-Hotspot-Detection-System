import matplotlib
matplotlib.use("Agg")
from notebook_support import run_cells
from IPython.display import display
if __name__ == "__main__":
    run_cells(5, 110, globals(), charts=True)
    run_cells(113, 166, globals(), charts=True)
    run_cells(166, 193, globals(), charts=True)
    run_cells(193, 217, globals(), charts=True)
    run_cells(217, 226, globals(), charts=True)
    run_cells(226, 244, globals(), charts=True)
    run_cells(244, 262, globals(), charts=True)
    run_cells(262, 289, globals(), charts=True)
    run_cells(289, 316, globals(), charts=True)
