import pandas as pd
from pathlib import Path

# --- 설정 (당신의 파일명에 맞게 조정) ---
FILE_PATH = Path("massbank_filtered_L256.parquet")

def analyze_folder_distribution():
    """
    Parquet 파일을 로드하고, domain_folder 별로 고유한 항목의 개수를 계산합니다.
    """
    if not FILE_PATH.exists():
        print(f"\n❌ Error: Data file not found at {FILE_PATH}. Check your path.")
        return

    try:
        print(f"\nLoading data from {FILE_PATH}...")
        df = pd.read_parquet(FILE_PATH)
        print(f"Data loaded successfully. Total records: {len(df)}")

    except ImportError:
        print("\n❌ CRITICAL ERROR: Missing 'pyarrow' or 'fastparquet'. Install with: pip install pyarrow")
        return
    except Exception as e:
        print(f"\n❌ Failed to read Parquet file: {e}")
        return

    # --- 핵심 분석: 폴더별 고유 항목 개수 계산 ---
    
    # 1. 고유 값 개수를 계산할 컬럼 지정
    unique_cols = ['smiles', 'iupac', 'instrument_type', 'instrument']
    
    # 2. domain_folder로 그룹화하고 각 컬럼에 대해 nunique()를 적용
    summary_df = df.groupby('domain_folder')[unique_cols].nunique()
    
    # 3. 전체 레코드(row) 개수 추가 (폴더별 크기)
    summary_df['Total Records'] = df['domain_folder'].value_counts()
    
    # 4. 컬럼명 정돈 (가독성 향상)
    summary_df.rename(columns={
        'smiles': 'Unique SMILES',
        'iupac': 'Unique IUPAC',
        'instrument_type': 'Unique Instrument Types',
        'instrument': 'Unique Instruments'
    }, inplace=True)
    
    # 5. 결과를 출력
    print("\n" + "="*80)
    print("🎯 STATISTICAL SUMMARY: Unique Counts Grouped by Domain Folder")
    print("="*80)
    # 전체 데이터를 표시하기 위해 to_string() 사용
    print(summary_df.sort_values(by='Total Records', ascending=False).to_string())
    print("="*80)


if __name__ == "__main__":
    analyze_folder_distribution()