import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset, WeightedRandomSampler # <--- WeightedRandomSampler 임포트
from transformers import AutoTokenizer
import config
from tqdm import tqdm

def get_tokenizer():
    """Initializes and returns the tokenizer."""
    return AutoTokenizer.from_pretrained(
            config.TEXT_ENCODER['model_name']
        )

def interpolate_spectrum(peak_list, common_mz_axis):
    """
    Converts a sparse list of (mz, intensity) peaks into a dense,
    fixed-length vector by interpolation.
    """
    # [BUG FIX] .size (Numpy) -> len() (Python List)
    if peak_list is None or len(peak_list) < 2:
        return np.zeros(config.COMMON_LENGTH, dtype=np.float32)

    try:
        mzs, intensities = zip(*peak_list)
        mzs = np.array(mzs, dtype=np.float32)
        intensities = np.array(intensities, dtype=np.float32)

        sort_indices = mzs.argsort()
        mzs = mzs[sort_indices]
        intensities = intensities[sort_indices]
        
        interpolated_y = np.interp(common_mz_axis, mzs, intensities, left=0.0, right=0.0)

        min_y, max_y = interpolated_y.min(), interpolated_y.max()
        if max_y - min_y > 1e-10:
            normalized_y = (interpolated_y - min_y) / (max_y - min_y)
        else:
            normalized_y = interpolated_y
            
        return normalized_y.astype(np.float32)

    except Exception as e:
        print(f"Warning: Error interpolating peak list {peak_list[:2]}...: {e}")
        return np.zeros(config.COMMON_LENGTH, dtype=np.float32)

class MassBankDataset(Dataset):
    """
    PyTorch Dataset for MassBank ZSR.
    (is_train 플래그 추가)
    """
    def __init__(self, df, tokenizer, is_train=False): 
        self.df = df
        self.tokenizer = tokenizer
        self.is_train = is_train
        
        self.common_mz_axis = np.linspace(
            config.MS_X_MIN, 
            config.MS_X_MAX, 
            config.COMMON_LENGTH,
            dtype=np.float32
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        smiles = row.get('smiles')
        text_prompt = f"{smiles}"
        
        tokenized_text = self.tokenizer(
            text_prompt,
            max_length=config.TEXT_ENCODER['max_length'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        peak_list = row['peaks']
        spectrum_vector = interpolate_spectrum(peak_list, self.common_mz_axis)
        
        # (향후 데이터 증강을 여기에 추가할 수 있음)
        # if self.is_train:
        #    spectrum_vector = apply_augmentations(spectrum_vector, config.MS_AUGMENTATIONS)
        
        return {
            'spectrum': torch.from_numpy(spectrum_vector.copy()).unsqueeze(0),
            'input_ids': tokenized_text['input_ids'].squeeze(0),
            'attention_mask': tokenized_text['attention_mask'].squeeze(0)
        }

# --- [수정된 함수] ---
def prepare_dataloaders():
    """
    (MODIFIED)
    WeightedRandomSampler를 사용해 MoNA(91%)와 MassBank(9%)의
    훈련 데이터 불균형을 50:50으로 강제 교정합니다.
    """
    
    print("Loading datasets...")
    try:
        # config.py에 이 두 경로가 정의되어 있어야 함
        df_massbank = pd.read_parquet(config.MASSBANK_FILE)
        df_mona = pd.read_parquet(config.MONA_FILE)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        return None, None
    except AttributeError:
        print("Error: config.py에 MASSBANK_FILE 또는 MONA_FILE 변수가 없습니다.")
        return None, None
        
    df_massbank = df_massbank.dropna(subset=['smiles'])
    df_mona = df_mona.dropna(subset=['smiles'])
    
    print("Performing Zero-Shot split on MassBank (for clean test set)...")
    unique_smiles_massbank = df_massbank['smiles'].unique()
    
    np.random.seed(config.RANDOM_SEED)
    np.random.shuffle(unique_smiles_massbank)
    
    split_idx = int(len(unique_smiles_massbank) * config.TRAIN_TEST_SPLIT_RATIO)
    train_smiles_massbank = set(unique_smiles_massbank[:split_idx])
    test_smiles_massbank = set(unique_smiles_massbank[split_idx:])
    
    train_massbank_df = df_massbank[df_massbank['smiles'].isin(train_smiles_massbank)].reset_index(drop=True)
    test_massbank_df = df_massbank[df_massbank['smiles'].isin(test_smiles_massbank)].reset_index(drop=True)
    df_mona = df_mona.reset_index(drop=True) # MoNA는 모두 훈련용

    tokenizer = get_tokenizer()
    
    # 1. 두 훈련 데이터셋 생성
    train_dataset_massbank = MassBankDataset(train_massbank_df, tokenizer, is_train=True)
    train_dataset_mona = MassBankDataset(df_mona, tokenizer, is_train=True)
    
    # 2. 하나의 거대한 훈련셋으로 결합
    train_dataset = ConcatDataset([train_dataset_massbank, train_dataset_mona])
    
    # 3. 깨끗한 테스트셋 생성 (MassBank Only)
    test_dataset = MassBankDataset(test_massbank_df, tokenizer, is_train=False)
    
    len_massbank_train = len(train_dataset_massbank)
    len_mona_train = len(train_dataset_mona)
    
    print("-" * 80)
    print(f"Total Train Spectra (MassBank): {len_massbank_train:,} ({(len_massbank_train / len(train_dataset))*100:.1f}%)")
    print(f"Total Train Spectra (MoNA): {len_mona_train:,} ({(len_mona_train / len(train_dataset))*100:.1f}%)")
    print(f"Total Train Spectra (Combined): {len(train_dataset):,}")
    print(f"Total Test Spectra (MassBank ZSR): {len(test_dataset):,}")
    print("-" * 80)

    # --- [WeightedRandomSampler 로직 시작] ---
    print("Calculating weights for WeightedRandomSampler to fix 91/9 domain imbalance...")
    
    # MassBank 샘플은 높은 가중치를, MoNA 샘플은 낮은 가중치를 받음 (샘플 수에 역비례)
    weight_massbank = 1.0 / len_massbank_train
    weight_mona = 1.0 / len_mona_train
    
    # ConcatDataset 순서에 맞게 가중치 리스트 생성
    # [MassBank 가중치] * 107k개 + [MoNA 가중치] * 1162k개
    weights_list = [weight_massbank] * len_massbank_train + [weight_mona] * len_mona_train
    weights = torch.DoubleTensor(weights_list)
    
    # 샘플러 생성: 
    # 훈련 세트(127만개) 크기만큼, 위에서 정의한 50:50 확률로 뽑음
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
    
    print("Weighted sampler created. Training batches will now be 50% MassBank, 50% MoNA.")
    # --- [WeightedRandomSampler 로직 끝] ---
    
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        sampler=sampler,  # shuffle=True 대신 sampler 사용
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False, 
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )
    
    return train_loader, test_loader

# --- (if __name__ == '__main__' 부분은 수정 없음) ---
# ... (이하 동일) ...