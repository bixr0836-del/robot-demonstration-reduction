from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
d=pd.read_csv(root/'results/fmb_holdout.csv')
table=d.groupby(['fraction','method','shape']).loss.mean().groupby(['fraction','method']).mean().unstack()
table.to_csv(root/'results/fmb_summary.csv')
print(table.round(3))
