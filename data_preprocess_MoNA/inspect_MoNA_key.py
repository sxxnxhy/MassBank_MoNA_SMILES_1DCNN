

# inspect_mona_keys.py (수정됨)
import ijson
import pprint  # json 대신 pprint 임포트
import sys

MONA_JSON_FILE = "C:\\Users\\syoo\\Downloads\\MoNA-export-All_Spectra-json\\MoNA-export-All_Spectra.json" 

print(f"Inspecting first item from {MONA_JSON_FILE} to find keys...")
print("="*80)

try:
    with open(MONA_JSON_FILE, 'rb') as f:
        parser = ijson.items(f, 'item')
        
        # 첫 번째 스펙트럼 객체 가져오기
        first_spectrum_obj = next(parser)
        
        # --- 수정된 부분 ---
        # json.dumps 대신 pprint.pprint 사용
        pprint.pprint(first_spectrum_obj)
        # --- 수정 끝 ---

except FileNotFoundError:
    print(f"Error: File not found at {MONA_JSON_FILE}")
    sys.exit(1)
except Exception as e:
    print(f"An error occurred: {e}")
    print("Is the file a valid JSON array?")

print("="*80)
print("위 출력을 확인하여 'SMILES', 'peaks', 'quality' 등에 해당하는")
print("정확한 키(key) 이름을 찾으세요.")
print("예: 'spectrum', 'metaData', 'compound', 'library'")