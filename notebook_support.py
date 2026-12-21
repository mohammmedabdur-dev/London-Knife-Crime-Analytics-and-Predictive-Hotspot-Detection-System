from pathlib import Path
import os, json, re
ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "London_Knife_Crime_Complete.ipynb"
def run_cells(start, end, namespace, charts=False):
    import matplotlib.pyplot as plt
    os.chdir(ROOT)
    cells = json.loads(NOTEBOOK.read_text(encoding='utf-8'))['cells']
    original = plt.show
    counter = 0
    def save(*args, **kwargs):
        nonlocal counter
        for number in plt.get_fignums():
            fig = plt.figure(number)
            title = next((ax.get_title() for ax in fig.axes if ax.get_title()), 'chart')
            slug = re.sub(r'[^a-zA-Z0-9]+', '_', title).strip('_')
            folder = ROOT / 'Visualizations' / ('Sprint_1' if start < 110 else 'Sprint_2')
            counter += 1
            fig.savefig(folder / f'{start:03d}_{counter:02d}_{slug}.png', dpi=180, bbox_inches='tight')
        plt.close('all')
    if charts: plt.show = save
    try:
        for i in range(start,end):
            cell = cells[i]
            if cell['cell_type'] != 'code': continue
            code = ''.join(cell['source'])
            exec(compile(code, f'notebook_cell_{i}', 'exec'), namespace)
    finally: plt.show = original
