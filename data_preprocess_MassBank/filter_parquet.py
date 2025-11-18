import pandas as pd
from transformers import AutoTokenizer
from tqdm import tqdm
from pathlib import Path
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- CONFIG PARAMETERS ---
TARGET_MAX_LENGTH = 200 # <--- Final decision to match standard BERT size
PREPROCESSED_FILE = "massbank_preprocessed.parquet" 
OUTPUT_FILE = "massbank_filtered_L200.parquet" # <--- New output file name
TEXT_ENCODER_NAME = 'allenai/scibert_scivocab_cased'
# --- END CONFIG ---

def filter_and_save():
    """
    Parquet 파일을 로드하여, 256 토큰을 초과하는 프롬프트를 가진 레코드를 제거하고 저장합니다.
    """
    print("--- Starting Outlier Filtering (Target L=256) ---")
    
    try:
        df = pd.read_parquet(PREPROCESSED_FILE)
    except FileNotFoundError:
        logging.error(f"Error: Directory not found: {PREPROCESSED_FILE}.")
        return

    tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER_NAME)
    initial_count = len(df)
    
    # 1. 프롬프트 길이 계산 및 필터링 마스크 생성
    is_short_enough = []
    
    # Logic to build prompt (must match dataset.py exactly)
    def get_safe_string(row, key):
        val = row.get(key)
        if pd.isna(val) or val is None or str(val).strip() == "":
            return None
        return str(val).strip()

    for index in tqdm(range(initial_count), desc="Checking Token Lengths"):
        row = df.iloc[index]
        
        smiles = get_safe_string(row, 'smiles')
        iupac = get_safe_string(row, 'iupac')
        domain = get_safe_string(row, 'domain_folder')
        inst_type = get_safe_string(row, 'instrument_type')
        instrument = get_safe_string(row, 'instrument')

        prompt_parts = []
        if iupac: prompt_parts.append(f"Mass spectrum of: {iupac}.")
        if smiles: prompt_parts.append(f"SMILES structure: {smiles}.")
        
        # 유효성 검사 (SMILES나 IUPAC 없으면 유효하지 않음)
        if not iupac and not smiles: 
            is_short_enough.append(False)
            continue 

        if domain: prompt_parts.append(f"Acquired from: {domain}.")
        if inst_type: prompt_parts.append(f"Instrument type: {inst_type}.")
        if instrument: prompt_parts.append(f"Instrument model: {instrument}.")

        text_prompt = " ".join(prompt_parts)
        
        # 2. 토큰 길이 계산
        # truncation=False로 원본 길이 확인
        encoding = tokenizer(text_prompt, truncation=False, padding=False)
        token_count = len(encoding['input_ids'])
        
        is_short_enough.append(token_count <= TARGET_MAX_LENGTH)


    # 3. 필터링된 DataFrame 생성 및 저장
    df_filtered = df[is_short_enough].reset_index(drop=True)
    
    truncated_count = initial_count - len(df_filtered)
    
    print("\n" + "="*80)
    print("Filtering Summary:")
    print(f"  Target Max Length:    {TARGET_MAX_LENGTH} Tokens")
    print(f"  Initial Records:    {initial_count:,}")
    print(f"  Truncated/Removed:  {truncated_count:,}")
    print(f"  Final Records Kept: {len(df_filtered):,}")
    print(f"  Loss of Data:       {(truncated_count / initial_count):.2%}")
    print("="*80)
    
    if len(df_filtered) == 0:
        logging.error("All data was filtered out.")
        return

    # 4. 새로운 Parquet 파일로 저장
    df_filtered.to_parquet(OUTPUT_FILE, index=False)
    logging.info(f"\n✅ Filtering complete. New data saved to: {OUTPUT_FILE}")

if __name__ == "__main__":
    filter_and_save()