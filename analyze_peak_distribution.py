import pandas as pd
import numpy as np
from tqdm import tqdm
import logging
import sys

# 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def analyze_peak_distribution(parquet_file):
    """
    Parquet 파일을 로드하여, "피크 개수"의 전체 분포도(히스토그램)를
    출력합니다.
    """
    
    logging.info(f"Loading {parquet_file}...")
    try:
        df = pd.read_parquet(parquet_file)
    except FileNotFoundError:
        logging.error(f"Error: '{parquet_file}' not found.")
        return
    except Exception as e:
        logging.error(f"Error loading {parquet_file}: {e}")
        return

    logging.info(f"Found {len(df)} total records.")
    
    num_peaks_list = []

    # 1. 모든 스펙트럼의 피크 개수를 리스트에 저장
    for peak_list in tqdm(df['peaks'], desc=f"Scanning peaks in {parquet_file}"):
        if peak_list is None or len(peak_list) == 0:
            continue
        num_peaks_list.append(len(peak_list))

    if not num_peaks_list:
        logging.warning("No valid peak data found.")
        return

    # 2. 피크 개수 리스트를 Numpy 배열로 변환
    num_peaks_arr = np.array(num_peaks_list)

    # 3. 분포도를 확인하기 위한 "구간 (bins)" 정의
    # 99%의 데이터(Centroid)가 몰려있는 0-1000 구간은 잘게 쪼개고,
    # 1%의 데이터(Profile)가 있는 1000+ 구간은 크게 쪼갭니다.
    bins = [
        0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
        125, 150, 175, 200, 250, 300, 400, 500, 750, 1000,
        2000, 5000, 10000, 50000, 100000,
        np.inf  # 100,000+ (361,421개짜리 포함)
    ]
    
    # 4. Pandas.cut을 사용해 각 스펙트럼이 어떤 구간에 속하는지 카테고리화
    # right=True는 (10, 20] (10 초과 20 이하)를 의미
    try:
        binned_counts = pd.cut(num_peaks_arr, bins=bins, right=True, precision=0)
    except Exception as e:
        logging.error(f"Error during binning: {e}")
        logging.error("Numpy/Pandas 버전 호환성 문제일 수 있습니다.")
        return

    # 5. 결과 출력
    print("\n" + "="*80)
    print(f"Peak Count Distribution for: {parquet_file}")
    print("="*80)
    print("Bin (Peak Count Range) | Number of Spectra in Bin")
    print("----------------------|---------------------------")
    
    # value_counts()를 사용하여 각 구간(bin)에 몇 개의 스펙트럼이 있는지 카운트
    # sort_index()를 사용하여 0-10, 10-20, ... 순서로 정렬
    distribution = binned_counts.value_counts().sort_index()
    
    print(distribution.to_string())
    print("="*80)

if __name__ == "__main__":
    # 두 파일을 차례로 분석
    try:
        analyze_peak_distribution(parquet_file="data_preprocess_MassBank/massbank_preprocessed.parquet")
        analyze_peak_distribution(parquet_file="data_preprocess_MoNA/mona_preprocessed.parquet")
    except Exception as e:
        logging.error(f"An unexpected error occurred: {e}")
        sys.exit(1)