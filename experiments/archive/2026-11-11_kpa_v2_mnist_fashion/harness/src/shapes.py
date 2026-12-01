import sys
import numpy as np

z = np.load(sys.argv[1])
for k in z.files:
    print(k, z[k].shape, z[k].dtype)
