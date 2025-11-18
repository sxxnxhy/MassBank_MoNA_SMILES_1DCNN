import pandas as pd
import numpy as np
from pathlib import Path
import sys

# --- CONFIG ---
PREPROCESSED_FILE = "massbank_preprocessed.parquet" 
# (If you ran the filter script, use "massbank_filtered_L256.parquet")
# PREPROCESSED_FILE = "massbank_filtered_L256.parquet"
# ---

def analyze_dataset_composition(parquet_file):
    """
    Analyzes the parquet file for compound and domain composition.
    (MODIFIED: Skips N/A values for deep dive)
    """
    
    print(f"Loading {parquet_file}...")
    try:
        df = pd.read_parquet(parquet_file)
    except FileNotFoundError:
        print(f"Error: '{parquet_file}' not found.")
        return

    print(f"Successfully loaded {len(df):,} total records.")
    
    # --- [MODIFIED] Filter out N/A SMILES *before* analysis ---
    df_valid = df.dropna(subset=['smiles'])
    df_valid = df_valid[df_valid['smiles'].str.strip() != ""]
    # Handle potential "N/A" strings
    df_valid = df_valid[df_valid['smiles'].str.upper() != "N/A"]
    
    print(f"Found {len(df_valid):,} records with valid SMILES.")

    # --- 1. Overall Statistics ---
    print("\n" + "="*80)
    print("Overall Statistics (Valid SMILES only)")
    print("="*80)
    num_records = len(df_valid)
    num_compounds = df_valid['smiles'].nunique()
    num_domains = df_valid['domain_folder'].nunique()
    num_inst_types = df_valid['instrument_type'].nunique()

    print(f"Total Valid Records: {num_records:,}")
    print(f"Unique Compounds (SMILES): {num_compounds:,}")
    print(f"Unique Domains (Folders):  {num_domains:,}")
    print(f"Unique Instrument Types: {num_inst_types:,}")

    # --- 2. Top 20 Most Frequent Compounds (from valid data) ---
    print("\n" + "="*80)
    print("Top 20 Most Frequent Compounds (by SMILES)")
    print("="*80)
    
    compound_counts = df_valid.groupby('smiles').agg(
        record_count=('smiles', 'size'),
        common_name=('iupac', lambda x: x.mode().iloc[0] if not x.mode().empty else "N/A")
    ).nlargest(20, 'record_count')
    
    print(compound_counts.to_string())

    # --- 3. Deep Dive on the #1 *REAL* Compound ---
    if len(compound_counts) == 0:
        print("No compound data found.")
        return

    top_compound_smiles = compound_counts.index[0]
    top_compound_name = compound_counts.iloc[0]['common_name']
    
    print("\n" + "="*80)
    print(f"Deep Dive: Analysis of Top Compound (Caffeine)")
    print(f"SMILES: {top_compound_smiles}")
    print(f"Name:   {top_compound_name}")
    print("="*80)

    # Filter the *valid* dataframe for this top compound
    df_compound = df_valid[df_valid['smiles'] == top_compound_smiles]
    
    print(f"Found {len(df_compound)} records for this compound.")

    # (A) Distribution by Domain (Folder)
    print("\n--- Distribution by Domain (Folder) ---")
    print(df_compound['domain_folder'].value_counts().to_string())
    
    # (B) Distribution by Instrument Type
    print("\n--- Distribution by Instrument Type ---")
    print(df_compound['instrument_type'].value_counts().to_string())
    
    # (C) Distribution by Instrument Model
    print("\n--- Distribution by Instrument Model ---")
    print(df_compound['instrument'].value_counts().head(15).to_string())
    print("="*80)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        parquet_file = sys.argv[1]
    else:
        parquet_file = PREPROCESSED_FILE
        
    if not Path(parquet_file).exists():
        print(f"Error: File not found: {parquet_file}")
        print("Trying 'massbank_filtered_L256.parquet'...")
        parquet_file = "massbank_filtered_L256.parquet"
        if not Path(parquet_file).exists():
            print("Error: Neither 'massbank_preprocessed.parquet' nor 'massbank_filtered_L256.parquet' found.")
            sys.exit(1)
            
    analyze_dataset_composition(parquet_file)