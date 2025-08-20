import json
import os
import pandas as pd
import numpy as np

# --------- Settings (you can tweak) ----------
TRAIN = "UNSW_NB15_training-set.csv"
TEST  = "UNSW_NB15_testing-set.csv"

OUTPUT_DATASET = "dataset.csv"
WRITE_PER_CLASS = True          # also write per-class CSVs to per_class/
BALANCE = True                  # cap very large classes for balance
MAX_PER_CLASS = 60000           # cap after mapping (adjust for your RAM/time)
RANDOM_STATE = 42
# ---------------------------------------------

def norm_colnames(df):
    df.columns = [c.strip() for c in df.columns]
    # unify common case differences
    rename = {}
    if "Label" in df.columns: rename["Label"] = "label"
    if "attack_cat" in df.columns: rename["attack_cat"] = "attack_cat"
    if "Stime" in df.columns: rename["Stime"] = "Stime"
    if "Ltime" in df.columns: rename["Ltime"] = "Ltime"
    return df.rename(columns=rename)

def load_unsw():
    dfs = []
    for f in [TRAIN, TEST]:
        if not os.path.exists(f):
            raise FileNotFoundError(f"Missing file: {f}")
        df = pd.read_csv(f, low_memory=False)
        df = norm_colnames(df)
        dfs.append(df)
    all_df = pd.concat(dfs, ignore_index=True)
    return all_df

WEB_SERVICES = {"http","https","http_proxy","ssl"}
FTP_SSH_SERVICES = {"ftp","ftp-data","ssh"}

def to_str_lower(x):
    s = str(x) if not pd.isna(x) else ""
    return s.strip().lower()

def map_row(row):
    # pull fields safely
    ac = to_str_lower(row.get("attack_cat", ""))
    service = to_str_lower(row.get("service", ""))
    lbl = row.get("label", np.nan)

    # Benign
    if (pd.notna(lbl) and int(lbl) == 0) or ac in {"", "-", "normal"}:
        return "Benign"

    # Direct mappings
    if ac == "reconnaissance":
        return "Port Scan"
    if ac == "dos":
        return "DoS/DDoS"
    if ac == "backdoors":
        return "Botnet/Beaconing"
    if ac in {"worms", "shellcode"}:
        return "Infiltration"

    # Heuristics for Exploits / Generic / Fuzzers / Analysis
    if ac == "exploits":
        if service in WEB_SERVICES:
            return "Web Attack"
        if (service in FTP_SSH_SERVICES) or (row.get("is_ftp_login", 0) == 1) or (row.get("ct_ftp_cmd", 0) > 0):
            return "Brute-Force Login"
        return "Web Attack"  # default Exploits → Web

    if ac == "generic":
        if (service in FTP_SSH_SERVICES) or (row.get("is_ftp_login", 0) == 1) or (row.get("ct_ftp_cmd", 0) > 0):
            return "Brute-Force Login"
        if service in WEB_SERVICES:
            return "Web Attack"
        return "DoS/DDoS"  # safe fallback

    if ac in {"fuzzers", "analysis"}:
        # route by service: web → Web Attack, else → DoS/DDoS
        if service in WEB_SERVICES:
            return "Web Attack"
        return "DoS/DDoS"

    # Final fallback
    return "DoS/DDoS"

def main():
    df = load_unsw()

    # Keep a copy of original for mapping fields we will drop
    df_original = df.copy()

    # Standardize key columns
    if "label" not in df.columns and "Label" in df_original.columns:
        df["label"] = df_original["Label"]
    if "attack_cat" not in df.columns and "attack_cat" in df_original.columns:
        df["attack_cat"] = df_original["attack_cat"]

    # Make sure numbers where expected
    if "label" in df.columns:
        df["label"] = pd.to_numeric(df["label"], errors="coerce")

    # Build new 7-class label
    mapped = df.apply(map_row, axis=1)
    df["__mapped_label__"] = mapped

    # Drop identifiers / timestamps (not useful for training)
    DROP_COLS = ["srcip","dstip","Stime","Ltime","attack_cat","label"]  # keep only our new label
    for c in DROP_COLS:
        if c in df.columns:
            df.drop(columns=[c], inplace=True)

    # Rename mapped label to 'label' (what your trainer expects)
    df.rename(columns={"__mapped_label__": "label"}, inplace=True)

    # Clean any fully-empty columns (rare)
    df = df.dropna(axis=1, how="all")

    # Save class counts before balancing
    counts_before = df["label"].value_counts(dropna=False).to_dict()

    # Balance (optional)
    if BALANCE:
        dfs = []
        rng = np.random.default_rng(RANDOM_STATE)
        for cls, sub in df.groupby("label", sort=False):
            if len(sub) > MAX_PER_CLASS:
                sub = sub.sample(n=MAX_PER_CLASS, random_state=RANDOM_STATE)
            dfs.append(sub)
        df = pd.concat(dfs, ignore_index=True)

    # Shuffle
    df = df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)

    # Save dataset
    df.to_csv(OUTPUT_DATASET, index=False)

    # Save class counts after balancing
    counts_after = df["label"].value_counts(dropna=False).to_dict()
    with open("class_counts_before_after.json","w") as f:
        json.dump({"before": counts_before, "after": counts_after}, f, indent=2)

    print(f"Wrote {OUTPUT_DATASET} with shape {df.shape}")
    print("Class counts BEFORE balance:", counts_before)
    print("Class counts AFTER  balance:", counts_after)

    # Optionally also write per-class CSVs (useful if you want Option B)
    if WRITE_PER_CLASS:
        os.makedirs("per_class", exist_ok=True)
        for cls, sub in df.groupby("label", sort=False):
            safe = cls.lower().replace("/","_").replace(" ","_").replace("-","").replace("__","_")
            out = os.path.join("per_class", f"{safe}.csv")
            sub.to_csv(out, index=False)
        print("Per-class CSVs saved under per_class/")

if __name__ == "__main__":
    main()
