import sys, os, time, nbformat
from nbclient import NotebookClient
p = os.path.abspath(sys.argv[1]); nb = nbformat.read(p, 4)
def start(cell, cell_index): print(time.strftime("%H:%M:%S"), "hücre", cell_index, flush=True)
c = NotebookClient(nb, timeout=None, kernel_name="python3", resources={"metadata": {"path": os.path.dirname(p)}}, on_cell_execute=start)
try: c.execute()
finally: nbformat.write(nb, p)
print("BİTTİ")
