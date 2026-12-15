"""Job: print safe, schema-level facts about every file (no data values).
Imports: src.config, src.data_io. Exports: nothing (run as a script)."""
from src import config, data_io


def main():
    tables = [
        ("feeder", data_io.load_feeders, config.FEEDER_ID),
        ("inspection", data_io.load_inspections, config.INSPECTION_ID),
    ]
    for name, loader, id_col in tables:
        ids = {}
        for split in config.SPLITS:
            df = loader(split)
            ids[split] = set(df[id_col].dropna())
            print(f"\n[{name} / {split}] rows={len(df)} entities={len(ids[split])}")
            for col in df.columns:
                print(f"  {col}: {df[col].dtype}, missing={int(df[col].isna().sum())}")
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            print(f"{name}: ids shared by {a} and {b} = {len(ids[a] & ids[b])}")


if __name__ == "__main__":
    main()