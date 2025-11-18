# create_mona_parquet.py
import ijson
import pandas as pd
import numpy as np
from rdkit import Chem
from tqdm import tqdm
import sys
import decimal # 'Decimal' 타입을 float로 변환하기 위해 임포트

# --- 1. 설정 (필요시 이 부분만 수정) ---

# MoNA JSON 파일 경로
MONA_JSON_FILE = "C:\\Users\\syoo\\Downloads\\MoNA-export-All_Spectra-json\\MoNA-export-All_Spectra.json" 
# 출력될 Parquet 파일 경로
OUTPUT_PARQUET_FILE = "mona_preprocessed.parquet"

# 품질 점수(score['score'])의 최소값.
# 3.75가 보였으니, 3.0 이상만 저장하도록 설정 (과적합 방지에 도움)
MINIMUM_QUALITY_SCORE = 3.0 

# 'category': 'none' (제출된 원본)과 'computed' (계산된) SMILES 중
# 어떤 것을 우선할지 결정합니다. 'computed'가 더 표준화되어 좋을 수 있습니다.
# (옵션: 'computed', 'none')
SMILES_PRIORITY = 'computed' 

# --- 2. 파싱 헬퍼 함수 ---

def parse_spectrum_string(spectrum_str):
    """
    "mz1:int1 mz2:int2 ..." 형식의 문자열을
    Numpy 객체 배열로 변환합니다. (MassBank Parquet과 호환)
    """
    peaks_list = []
    if not spectrum_str or not isinstance(spectrum_str, str):
        return None
        
    try:
        for peak in spectrum_str.strip().split(' '):
            mz, intensity = peak.split(':')
            # 'Decimal' 타입을 만나도 float로 강제 변환
            peaks_list.append((float(mz), float(intensity)))
        
        if not peaks_list:
            return None
            
        # MassBank parquet와 형식을 맞추기 위해 numpy array로 변환
        return np.array(peaks_list, dtype=object)
        
    except Exception:
        return None # 형식 오류

def extract_smiles(compound_metadata, priority='computed'):
    """
    metaData 리스트에서 'computed' 또는 'none' 카테고리의 
    SMILES 값을 추출합니다.
    """
    smiles_computed = None
    smiles_none = None
    
    for item in compound_metadata:
        if item.get('name') == 'SMILES':
            if item.get('category') == 'computed':
                smiles_computed = item.get('value')
            elif item.get('category') == 'none':
                smiles_none = item.get('value')
                
    if priority == 'computed':
        return smiles_computed or smiles_none # 'computed' 우선
    else:
        return smiles_none or smiles_computed # 'none' 우선

# --- 3. 메인 파싱 로직 ---

def main():
    print(f"Starting MoNA JSON parsing (Streaming)...")
    print(f"Input: {MONA_JSON_FILE}")
    print(f"Output: {OUTPUT_PARQUET_FILE}")
    
    processed_data = []
    total_spectra = 0
    filtered_quality = 0
    filtered_rdkit = 0
    filtered_missing = 0
    filtered_malformed = 0

    try:
        with open(MONA_JSON_FILE, 'rb') as f:
            # 'item'은 JSON 파일의 최상위 리스트(Array)에 있는 각 객체를 순회
            parser = ijson.items(f, 'item')
            
            for spectrum_obj in tqdm(parser, desc="Parsing MoNA (ijson)"):
                total_spectra += 1
                
                try:
                    # 1. 품질 점수 필터링
                    # Decimal을 float로 변환하여 비교
                    score = float(spectrum_obj.get('score', {}).get('score', 0))
                    if score < MINIMUM_QUALITY_SCORE:
                        filtered_quality += 1
                        continue

                    # 2. SMILES 추출
                    compound_list = spectrum_obj.get('compound')
                    if not compound_list or not isinstance(compound_list, list) or len(compound_list) == 0:
                        filtered_missing += 1
                        continue
                        
                    compound_metadata = compound_list[0].get('metaData')
                    if not compound_metadata:
                        filtered_missing += 1
                        continue
                        
                    smiles = extract_smiles(compound_metadata, priority=SMILES_PRIORITY)
                    if not smiles:
                        filtered_missing += 1
                        continue # SMILES 정보 없음

                    # 3. RDKit 유효성 검사 (필수)
                    if Chem.MolFromSmiles(smiles) is None:
                        filtered_rdkit += 1
                        continue # 유효하지 않은 SMILES

                    # 4. 피크 문자열 파싱
                    peaks_str = spectrum_obj.get('spectrum')
                    peaks_array = parse_spectrum_string(peaks_str)
                    
                    if peaks_array is None:
                        filtered_missing += 1
                        continue # 유효하지 않은 피크

                    # 5. parquet와 동일한 형식으로 저장
                    processed_data.append({
                        'smiles': smiles,
                        'peaks': peaks_array
                        # (MassBank parquet에 다른 컬럼이 있다면 여기에 추가)
                    })
                
                except (KeyError, TypeError, AttributeError, decimal.InvalidOperation):
                    # 구조가 깨진 객체 무시
                    filtered_malformed += 1
                    continue

    except FileNotFoundError:
        print(f"Error: Input file not found at {MONA_JSON_FILE}")
        sys.exit(1)
    except Exception as e:
        print(f"\nAn error occurred during parsing at spectrum #{total_spectra}: {e}")
        print("Please check your JSON structure.")
        sys.exit(1)

    print("\n" + "="*80)
    print("Parsing Complete.")
    print(f"Total spectra processed: {total_spectra:,}")
    print(f"  Kept spectra: {len(processed_data):,}")
    print(f"  Filtered (Missing SMILES/Peaks): {filtered_missing:,}")
    print(f"  Filtered (Quality < {MINIMUM_QUALITY_SCORE}): {filtered_quality:,}")
    print(f"  Filtered (Invalid SMILES by RDKit): {filtered_rdkit:,}")
    print(f"  Filtered (Malformed JSON objects): {filtered_malformed:,}")
    print("="*80)
    
    if not processed_data:
        print("Error: No data was processed. Please check your Key Path settings.")
        sys.exit(1)

    print("Converting to Pandas DataFrame...")
    df = pd.DataFrame(processed_data)

    print(f"Saving to {OUTPUT_PARQUET_FILE}...")
    df.to_parquet(OUTPUT_PARQUET_FILE, index=False, engine='pyarrow')

    print("✅ Done.")
    print("\n이제 'massbank_preprocessed.parquet'와 'mona_preprocessed.parquet'를")
    print("병합(concatenate)하여 최종 훈련 데이터셋을 만드세요.")

if __name__ == "__main__":
    main()