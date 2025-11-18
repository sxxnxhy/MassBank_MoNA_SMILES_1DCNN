import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import logging
import pyarrow

# 로깅 설정 (파일 읽기 오류 등을 출력)
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def parse_record(file_path, domain_name):

    #저장할 것
    smiles = None
    iupac = None
    peak_data = []
    instrument_type = None
    instrument = None
    
    
    is_reading_peaks = False
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()

                if line.startswith("//"):
                    if is_reading_peaks:
                        is_reading_peaks = False
                    continue
                
                if is_reading_peaks:
                    try:
                        parts = line.split()
                        if len(parts) >= 2:
                            mz = float(parts[0])
                            intensity = float(parts[1])
                            peak_data.append((mz, intensity))
                    except (ValueError, IndexError):
                        continue # 잘못된 형식의 피크 라인 무시
                    continue

                # 태그한 것 parsing
                if line.startswith("CH$SMILES:"):
                    smiles = line.split(":", 1)[1].strip()
                elif line.startswith("CH$IUPAC:"):
                    iupac = line.split(":", 1)[1].strip()
                elif line.startswith("AC$INSTRUMENT_TYPE:"):
                    instrument_type = line.split(":", 1)[1].strip()
                elif line.startswith("AC$INSTRUMENT:"):
                    instrument = line.split(":", 1)[1].strip()
                elif line.startswith("PK$PEAK:"):
                    is_reading_peaks = True

    except Exception as e:
        logging.warning(f"Error reading {file_path}: {e}")
        return None

    # SMILE이랑 Peak가 없으면 제외 (필수 데이터)
    if smiles and peak_data:
        return {
            "smiles": smiles,           # 텍스트 타겟 1
            "iupac": iupac,             # 텍스트 타겟 2
            "peaks": peak_data,         # 스펙트럼 입력
            "domain_folder": domain_name, # 도메인 1 (기관)
            "instrument_type": instrument_type, # 도메인 2 (기술)
            "instrument": instrument    # 도메인 3 (제품명)
        }
    else:
        return None # 필수 정보 누락

def main():


    # MassBank 데이터셋 폴더 경로
    root_dir = Path("../data")
    if not root_dir.exists():
        logging.error(f"Error: Directory not found: {root_dir}")
        logging.error("Please ensure 'MassBank-data-dev' is in the same directory.")
        return

    logging.info(f"Starting scan of {root_dir}...")
    all_records = []

    # 모든 하위 폴더와 .txt 파일 검토
    for dirpath, _, filenames in tqdm(os.walk(root_dir), desc="Scanning folders"):
        
        # 폴더명을 도메인으로 사용 ("Tokyo Univ" 같은 명칭)
        domain_name = Path(dirpath).name
        
        for filename in filenames:
            if filename.endswith(".txt"):
                file_path = Path(dirpath) / filename
                
                # 각 .txt 파일 parsing
                record = parse_record(file_path, domain_name)
                
                if record:
                    all_records.append(record)

    logging.info(f"\nScan complete. Found {len(all_records)} valid records.")
    
    if not all_records:
        logging.warning("No valid records found. Check directory path and file format.")
        return

    df = pd.DataFrame(all_records)
    output_file = "massbank_preprocessed.parquet"
    try:
        df.to_parquet(output_file, index=False)
        logging.info(f"\n✅ Preprocessing complete! Data saved to: {output_file}")
    except Exception as e:
        logging.error(f"Failed to save parquet file: {e}")
        return

    # --- 6. 데이터 요약 ---
    print("\n" + "="*80)
    print("Data Summary:")
    print(f"Total Records (SMILES+Peaks): {len(df)}")
    print(f"Unique Compounds (SMILES): {df['smiles'].nunique()}")
    
    print("\nTop 10 Domains (Folders):")
    print(df['domain_folder'].value_counts().head(10).to_string())
    
    print("\nTop 10 Instrument Types:")
    print(df['instrument_type'].value_counts().head(10).to_string())
    
    print("\nTop 10 Instruments:")
    print(df['instrument'].value_counts().head(10).to_string())
    
    print("\nExample Record (First row):")
    print(df.iloc[0])
    print("="*80)

if __name__ == "__main__":
    main()