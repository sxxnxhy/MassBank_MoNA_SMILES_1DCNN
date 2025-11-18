import pandas as pd
import numpy as np
from tqdm import tqdm
import logging

def analyze_mz_range(parquet_file="massbank_preprocessed.parquet"):
    """
    (MODIFIED)
    Analyzes m/z range AND peak counts to check for 
    mixed Centroid/Profile data.
    """
    
    print(f"Loading {parquet_file}...")
    try:
        df = pd.read_parquet(parquet_file)
    except FileNotFoundError:
        print(f"Error: '{parquet_file}' not found.")
        print("Please run dataset_parser.py first.")
        return
    except ImportError:
        print("Error: 'pyarrow' or 'fastparquet' library not found.")
        print("Please install it: pip install pandas pyarrow")
        return

    print(f"Found {len(df)} total records.")
    
    min_mz_list = []
    max_mz_list = []
    num_peaks_list = [] # <-- [NEW] 피크 개수를 저장할 리스트

    print("Analyzing m/z ranges and peak counts...")
    
    for peak_list in tqdm(df['peaks'], desc="Scanning peaks"):
        
        # --- [CRITICAL BUG FIX] ---
        # .size는 Numpy 속성입니다. 우리 Parquet은 Python list를 씁니다.
        if peak_list is None or len(peak_list) == 0:
        # --- [END FIX] ---
            continue

        # --- [NEW] 피크 개수 저장 ---
        num_peaks_list.append(len(peak_list))
        # --- [END NEW] ---

        # peak_list는 (mz, int) 튜플의 리스트입니다.
        try:
            # m/z 값 (각 쌍의 첫 번째 요소) 추출
            mzs = [p[0] for p in peak_list]
            if mzs:
                min_mz_list.append(min(mzs))
                max_mz_list.append(max(mzs))
        except (IndexError, TypeError, ValueError) as e:
            # 손상된 데이터 처리
            print(f"Warning: Found malformed peak data: {e}...")
            continue
            
    if not min_mz_list:
        print("Error: No valid peak data found.")
        return

    # Numpy-fy for percentile calculation
    min_mz_arr = np.array(min_mz_list)
    max_mz_arr = np.array(max_mz_list)
    num_peaks_arr = np.array(num_peaks_list) # <-- [NEW]

    # --- Final Statistics ---
    print("\n" + "="*80)
    print("m/z Range Analysis Results (Percentiles):")
    print("="*80)
    
    print("\n--- Minimum m/z (Spectrum Start) ---")
    print(f"  0th percentile (Abs. Min): {np.percentile(min_mz_arr, 0):.2f}")
    print(f"  5th percentile (Recommended MIN): {np.percentile(min_mz_arr, 5):.2f}")
    print(f" 10th percentile:                  {np.percentile(min_mz_arr, 10):.2f}")
    print(f" 50th percentile (Median):         {np.percentile(min_mz_arr, 50):.2f}")

    print("\n--- Maximum m/z (Spectrum End) ---")
    print(f" 50th percentile (Median):         {np.percentile(max_mz_arr, 50):.2f}")
    print(f" 90th percentile:                  {np.percentile(max_mz_arr, 90):.2f}")
    print(f" 95th percentile (Recommended MAX): {np.percentile(max_mz_arr, 95):.2f}")
    print(f"100th percentile (Abs. Max):      {np.percentile(max_mz_arr, 100):.2f}")
    print("="*80)

    # --- [NEW] 피크 개수 분석 섹션 ---
    print("\n--- Peak Count Analysis (Centroid vs. Profile) ---")
    print(f" 1st percentile (Min):   {np.percentile(num_peaks_arr, 1):.0f} peaks")
    print(f" 50th percentile (Median): {np.percentile(num_peaks_arr, 50):.0f} peaks")
    print(f" 90th percentile:          {np.percentile(num_peaks_arr, 90):.0f} peaks")
    print(f" 95th percentile:          {np.percentile(num_peaks_arr, 95):.0f} peaks")
    print(f" 99th percentile:          {np.percentile(num_peaks_arr, 99):.0f} peaks")
    print(f"100th percentile (Abs. Max): {np.percentile(num_peaks_arr, 100):.0f} peaks")
    print("="*80)
    print("NOTE: 이 분석 결과를 확인하세요:")
    print("  -> 만약 Median이 200 미만이고 99th/Max가 2000 이상이면,")
    print("  -> 사용자님의 의심대로 Centroid(진짜 피크)와 Profile(Full)이 섞인 것입니다.")
    print("="*80)
    # --- [END NEW] ---
    
    print("\nRecommendations:")
    print(f"  Set config.py 'MS_X_MIN' to: {np.percentile(min_mz_arr, 5):.0f}")
    print(f"  Set config.py 'MS_X_MAX' to: {np.percentile(max_mz_arr, 95):.0f}")
    print("="*80)

if __name__ == "__main__":
    # 스크립트 실행 시 MassBank와 MoNA 파일을 차례로 분석
    analyze_mz_range(parquet_file="massbank_preprocessed.parquet")
    analyze_mz_range(parquet_file="mona_preprocessed.parquet")