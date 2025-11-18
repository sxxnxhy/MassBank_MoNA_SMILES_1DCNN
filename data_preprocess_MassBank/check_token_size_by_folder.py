import pandas as pd
from transformers import AutoTokenizer
from tqdm import tqdm
from pathlib import Path
import os

# --- CONFIG PARAMETERS (Set the threshold for diagnosis) ---
TARGET_MAX_LENGTH = 200 # <--- 200 토큰을 초과하는 샘플을 걸러냄
PREPROCESSED_FILE = "massbank_preprocessed.parquet" 
TEXT_ENCODER_NAME = 'allenai/scibert_scivocab_cased'
# --- END CONFIG ---


def get_tokenizer():
    """Initializes and returns the tokenizer."""
    return AutoTokenizer.from_pretrained(TEXT_ENCODER_NAME)


def build_prompt_and_count(row, tokenizer):
    """
    Dynamically builds the full text prompt and returns its token count.
    (Logic copied from dataset.py)
    """
    
    # Safely retrieve the 6 fields
    def get_safe_string(row, key):
        val = row.get(key)
        if pd.isna(val) or val is None or str(val).strip() == "":
            return None
        return str(val).strip()

    smiles = get_safe_string(row, 'smiles')
    iupac = get_safe_string(row, 'iupac')

    # Build the prompt dynamically
    prompt_parts = []
    
    prompt_parts.append("A mass spectrum of a compound.")
    
    # 2. "키: [값]." 형식으로 핵심 화학 정보만 추가
    if smiles:
        prompt_parts.append(f"smiles structure: [{smiles}].")
    if iupac:
        prompt_parts.append(f"iupac name: [{iupac}].")
    # 모든 조각을 하나의 "문장"으로 합칩니다.
    text_prompt = " ".join(prompt_parts)
    
    # Tokenize and count (truncation=False to get true length)
    tokenizer = globals().get('tokenizer_instance')
    if tokenizer is None:
        tokenizer = get_tokenizer()
        globals()['tokenizer_instance'] = tokenizer
    
    encoding = tokenizer(text_prompt, truncation=False, padding=False)
    token_count = len(encoding['input_ids'])
    
    return token_count


def main():
    try:
        df = pd.read_parquet(PREPROCESSED_FILE)
    except FileNotFoundError:
        print(f"Error: '{PREPROCESSED_FILE}' not found. Run dataset_parser.py first.")
        return

    print(f"Analyzing {len(df):,} records. Filtering for > {TARGET_MAX_LENGTH} tokens...")
    
    # 결과를 저장할 리스트
    outliers = []
    
    # 모든 레코드를 순회하며 토큰 길이 계산
    for index, row in tqdm(df.iterrows(), total=len(df), desc="Checking Token Lengths"):
        token_count, domain = build_prompt_and_count(row, None)
        
        if token_count > TARGET_MAX_LENGTH:
            outliers.append({'count': token_count, 'domain': domain})

    df_outliers = pd.DataFrame(outliers)
    
    # --- 결과 출력 ---
    print("\n" + "="*80)
    print(f"OUTLIER REPORT (> {TARGET_MAX_LENGTH} Tokens):")
    print("="*80)
    
    if len(df_outliers) == 0:
        print(f"✅ Success: No records exceeded {TARGET_MAX_LENGTH} tokens.")
        return

    # 토큰 수 기준으로 내림차순 정렬
    df_outliers = df_outliers.sort_values(by='count', ascending=False)
    
    # 문제가 되는 도메인별 통계 (어떤 폴더가 가장 문제가 되는지)
    domain_counts = df_outliers['domain'].value_counts().head(10)
    
    print(f"Total Outliers Found: {len(df_outliers):,}")
    print(f"Percentage of Total Dataset: {len(df_outliers) / len(df) * 100:.2f}%")
    
    print("\n--- Top 10 Most Problematic Domains (Folders) ---")
    print(domain_counts.to_string())
    
    print("\n--- Top 10 Longest Files ---")
    print(df_outliers.head(10).to_string())
    print("="*80)


if __name__ == "__main__":
    main()