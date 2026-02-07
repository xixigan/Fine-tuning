import pandas as pd
from datasets import Dataset
df = pd.read_json('DISC-Law-SFT-Pair-QA-released.jsonl', lines=True)
print(df)
ds = Dataset.from_pandas(df)
print(ds[0])