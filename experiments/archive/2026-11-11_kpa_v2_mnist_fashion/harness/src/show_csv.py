import sys
import pandas as pd

pd.set_option("display.width", 240)
pd.set_option("display.max_rows", 400)
p = sys.argv[1]
d = pd.read_csv(p)
print(d.round(4).to_string(index=False))
