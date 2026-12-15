import pandas as pd

for s in ['train', 'val', 'test', 'challenge']:
    df = pd.read_parquet(f'data/processed/{s}.parquet')
    wtag_valid = (df['wtag'].notna() & (df['wtag'] != '')).mean()
    print(f'{s}: shape={df.shape}, cols={list(df.columns[:8])}, wtag_rate={wtag_valid:.3f}')
    if 'language_pair' in df.columns:
        print('  LPs:', df['language_pair'].value_counts().to_dict())
