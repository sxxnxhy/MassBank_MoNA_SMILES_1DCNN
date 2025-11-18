import pandas as pd
import numpy as np
from pathlib import Path
import sys
import warnings
from tqdm import tqdm

# --- CONFIG ---
# (필터링된 parquet 파일을 사용)
PREPROCESSED_FILE = "massbank_filtered_L256.parquet" 
OUTPUT_CSV_FILE = "domain_diversity_FULL.csv" # <--- [수정됨] 결과를 이 CSV 파일에 저장
# ---

def analyze_full_diversity(parquet_file):
    """
    Parquet 파일을 로드하여, "모든" 화합물에 대한
    도메인 및 장비 다양성 "표"를 CSV로 저장합니다.
    """
    
    print(f"Loading {parquet_file}...")
    try:
        df = pd.read_parquet(parquet_file)
    except FileNotFoundError:
        print(f"Error: '{parquet_file}' not found.")
        print("Please run 'filter_parquet.py' first.")
        return
    except ImportError:
        print("Error: 'pyarrow' or 'fastparquet' library not found.")
        print("Please install it: pip install pandas pyarrow")
        return

    print(f"Successfully loaded {len(df):,} total records.")
    
    # --- 1. 유효한 데이터만 필터링 ---
    df_valid = df.dropna(subset=['smiles'])
    df_valid = df_valid[df_valid['smiles'].str.strip() != ""]
    df_valid = df_valid[df_valid['smiles'].str.upper() != "N/A"]
    
    num_compounds = df_valid['smiles'].nunique()
    print(f"Found {len(df_valid):,} records for {num_compounds:,} unique compounds.")

    # --- 2. "모든" 화합물에 대해 다양성 분석 ---
    print(f"Analyzing domain diversity for all {num_compounds:,} compounds...")
    
    # SMILES를 기준으로 그룹화(groupby)하여 통계 계산
    # 'nunique()'는 고유한 값의 개수를 셉니다.
    
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        
        # 'agg'를 사용하여 집계
        df_summary = df_valid.groupby('smiles').agg(
            # 가장 흔한 IUPAC 이름을 대표 이름으로
            Common_Name=('iupac', lambda x: x.mode().iloc[0] if not x.mode().empty else "N/A"),
            Total_Records=('smiles', 'size'),
            Unique_Domains=('domain_folder', 'nunique'),
            Unique_Inst_Types=('instrument_type', 'nunique'),
            Unique_Instruments=('instrument', 'nunique')
        )

    # --- 3. 최종 "표" 생성 및 저장 ---
    
    # Total_Records 기준으로 내림차순 정렬
    df_summary = df_summary.sort_values(by="Total_Records", ascending=False)
    
    # 컬럼 순서 재배치
    columns_ordered = [
        "Total_Records", 
        "Unique_Domains", 
        "Unique_Inst_Types", 
        "Unique_Instruments", 
        "Common_Name"
    ]
    # (SMILES는 이제 인덱스(index)에 있음)
    df_summary = df_summary[columns_ordered]

    # 4. CSV 파일로 저장
    try:
        df_summary.to_csv(OUTPUT_CSV_FILE)
        print("\n" + "="*80)
        print(f"✅ ANALYSIS COMPLETE!")
        print(f"Full diversity table saved to: {OUTPUT_CSV_FILE}")
        print("="*80)
        
        # 상위 20개만 터미널에 미리보기로 출력
        print("\n--- Top 20 Most Diverse Compounds (Preview) ---")
        pd.set_option('display.max_rows', 20)
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', 200)
        pd.set_option('display.max_colwidth', 40)
        print(df_summary.head(20).to_string())
        
    except Exception as e:
        print(f"\nError saving CSV file: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        parquet_file = sys.argv[1]
    else:
        parquet_file = PREPROCESSED_FILE
        
    if not Path(parquet_file).exists():
        print(f"Error: File not found: {parquet_file}")
        print("Please run 'filter_parquet.py' first.")
        sys.exit(1)
            
    analyze_full_diversity(parquet_file)