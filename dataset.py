import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, ConcatDataset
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
    (Fixed ambiguity error)
    """
    if peak_list is None or peak_list.size < 2:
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
    (MODIFIED: Dynamically builds prompt, skipping missing keys)
    """
    def __init__(self, df, tokenizer):
        self.df = df
        self.tokenizer = tokenizer
        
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
        
        def get_safe_string(row, key):
            val = row.get(key)
            if pd.isna(val) or val is None or str(val).strip() == "":
                return None
            return str(val).strip()

        smiles = get_safe_string(row, 'smiles')
        # iupac = get_safe_string(row, 'iupac')

        prompt_parts = []
        
        prompt_parts.append(f"{smiles}")

        text_prompt = " ".join(prompt_parts)


        
        tokenized_text = self.tokenizer(
            text_prompt,
            max_length=config.TEXT_ENCODER['max_length'],
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        # Get and process spectrum
        peak_list = row['peaks']
        spectrum_vector = interpolate_spectrum(peak_list, self.common_mz_axis)
        
        return {
            'spectrum': torch.from_numpy(spectrum_vector).unsqueeze(0),
            'input_ids': tokenized_text['input_ids'].squeeze(0),
            'attention_mask': tokenized_text['attention_mask'].squeeze(0)
        }

def prepare_dataloaders():
    """
    Main function to load parquet, perform Zero-Shot split,
    and create train/val dataloaders.
    """
    
    print("Loading datasets...")
    try:
        df_massbank = pd.read_parquet(config.MASSBANK_FILE)
        df_mona = pd.read_parquet(config.MONA_FILE)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please run create_parquet.py and create_mona_parquet.py first.")
        return None, None
        
    df_massbank = df_massbank.dropna(subset=['smiles'])
    df_mona = df_mona.dropna(subset=['smiles'])
    print(f"Loaded {len(df_massbank)} MassBank records.")
    print(f"Loaded {len(df_mona)} MoNA records.")

    print("Performing Zero-Shot split on MassBank (for clean test set)...")
    unique_smiles_massbank = df_massbank['smiles'].unique()
    
    np.random.seed(config.RANDOM_SEED)
    np.random.shuffle(unique_smiles_massbank)
    
    split_idx = int(len(unique_smiles_massbank) * config.TRAIN_TEST_SPLIT_RATIO)
    train_smiles_massbank = set(unique_smiles_massbank[:split_idx])
    test_smiles_massbank = set(unique_smiles_massbank[split_idx:])
    
    train_massbank_df = df_massbank[df_massbank['smiles'].isin(train_smiles_massbank)].reset_index(drop=True)
    test_massbank_df = df_massbank[df_massbank['smiles'].isin(test_smiles_massbank)].reset_index(drop=True)

    print(f"  MassBank Train compounds: {len(train_smiles_massbank)} -> {len(train_massbank_df)} spectra")
    print(f"  MassBank Test (ZSR) compounds: {len(test_smiles_massbank)} -> {len(test_massbank_df)} spectra")
    print(f"  MoNA Train compounds: {df_mona['smiles'].nunique()} -> {len(df_mona)} spectra")

    tokenizer = get_tokenizer()
    
    # 1. Create the two training datasets
    train_dataset_massbank = MassBankDataset(train_massbank_df, tokenizer)
    train_dataset_mona = MassBankDataset(df_mona, tokenizer) # Re-use the same class.
    
    # 2. Combine them into one giant training set
    train_dataset = ConcatDataset([train_dataset_massbank, train_dataset_mona])
    
    # 3. Create the clean test dataset (MassBank only)
    test_dataset = MassBankDataset(test_massbank_df, tokenizer)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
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

if __name__ == '__main__':
    # Test the dataloader
    print("Testing MassBank Dataloader (Dynamic Rich Prompt)...")
    train_loader, test_loader = prepare_dataloaders()
    
    if train_loader:
        print("\n" + "="*80)
        print("Testing TRAIN batch loading...")
        train_batch = next(iter(train_loader))
        print(f"  Spectrum shape: {train_batch['spectrum'].shape}")
        print(f"  Input IDs shape: {train_batch['input_ids'].shape}")
        
        print("\nTesting one text prompt (dynamically built):")
        tokenizer = get_tokenizer()
        
        print(tokenizer.decode(train_batch['input_ids'][0], skip_special_tokens=True))
        
        print("\nTesting another text prompt (should be different):")
        print(tokenizer.decode(train_batch['input_ids'][1], skip_special_tokens=True))
        
        print("\n" + "="*80)
        print("✓ Dataloader test passed!")