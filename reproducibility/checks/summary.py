"""Bound absolute-information intervals while preserving the original measurements."""
from pathlib import Path
import pandas as pd
from numpy import log2
root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'data/4.1-main/endpoint-summary.csv')
budget=8*(1+.1*log2(.1)+.9*log2(.9))
cols=[k+s for k in ['answer','precise_state','sampled_prefix_bits'] for s in ['_lo','_hi']]
for col in cols:
    df[col]=df[col].clip(0,budget)
df.to_csv('recomputed/endpoint-bounded.csv',index=False)
