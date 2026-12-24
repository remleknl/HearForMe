"""Orijinal Colab notebook'undan yerel (Mac) sürümü üretir. Kullanım: build_local.py KAYNAK HEDEF PROJE_DIR ESC50 [--smoke]"""
import sys, nbformat
src, dst, proj, esc = sys.argv[1:5]
smoke = "--smoke" in sys.argv
nb = nbformat.read(src, 4)
keep = list(range(0, 46)) + [51, 52, 53]
def sub(s, a, b):
    assert a in s, f"bulunamadi: {a!r}"
    return s.replace(a, b)
cells = []
for i in keep:
    c = nb.cells[i]
    if c.cell_type == "code":
        c.outputs, c.execution_count = [], None
        s = c.source
        if i == 2:
            s += '\nprint("Apple GPU (MPS):", torch.backends.mps.is_available())'
        if i == 4:
            s = sub(s, "!git clone -q https://github.com/karolpiczak/ESC-50.git",
                    f'import os\nif not os.path.exists("ESC-50"):\n    !git clone -q --depth 1 https://github.com/karolpiczak/ESC-50.git')
        if i == 6 and smoke:
            s = sub(s, 'print("Toplam', 'meta = meta.groupby(["category","fold"]).head(1).reset_index(drop=True)\nprint("Toplam')
        if i == 18:
            s = sub(s, 'from google.colab import drive\ndrive.mount("/content/drive")\n\n', "")
            s = sub(s, '"/content/drive/MyDrive/HearForMe"', repr(proj))
        s = s.replace("/content/drive/MyDrive/HearForMe", proj)
        if i in (24, 51):
            s = sub(s, "num_workers=2", "num_workers=0")
            s = sub(s, "pin_memory=True", "pin_memory=False")
        if i == 30:
            s = sub(s, 'else "cpu"', 'else "mps" if torch.backends.mps.is_available() else "cpu"')
        if i == 39:
            s = sub(s, '    if is_cuda:\n        torch.cuda.synchronize()',
                    '    if is_cuda:\n        torch.cuda.synchronize()\n    elif str(device).startswith("mps"):\n        torch.mps.synchronize()')
            s = sub(s, 'if str(device).startswith("cuda") else None', 'if str(device).startswith(("cuda", "mps")) else None')
        if i == 35:  # MPS'te non_blocking aktarım etiketleri bozuyor
            s = sub(s, "non_blocking=True", "non_blocking=False")
        if i in (36, 52) and smoke:
            s = sub(s, "epochs=60", "epochs=1")
        assert "/content" not in s and "google.colab" not in s, i
        c.source = s
    cells.append(c)
nb.cells = cells
nb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}, "language_info": {"name": "python"}}
nbformat.write(nb, dst)
