import sys, pathlib
base = pathlib.Path("/home/zzp/code/cx_scmv_prf_mnist_min_20261110")
for name in sys.argv[1:]:
    p = base / name
    print("=" * 20, name, "=" * 20)
    print(p.read_text())
