import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import pandas as pd
import numpy as np
from tqdm import tqdm
import warnings
import sys

# SciBERT의 "가중치를 사용하지 않았다"는 경고를 무시
warnings.filterwarnings("ignore", "Some weights of the model checkpoint")

# --- CONFIG ---
MODEL_NAME = "seyonec/PubChem10M_SMILES_BPE_450k"
CSV_FILE = 'data_preprocess/domain_diversity_FULL.csv'
# 21,369개 화합물 전체를 테스트하면 VRAM/RAM이 부족할 수 있으므로, 
# 통계적으로 유의미한 2000개의 샘플을 사용합니다.
SAMPLE_SIZE = 21369 
# ---

def get_cls_token_embeddings(texts, model, tokenizer):
    device = model.device
    inputs = tokenizer(
        texts,
        padding='max_length',
        truncation=True,
        max_length=512, # "Simple Prompt" 길이
        return_tensors="pt"
    ).to(device)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    # [CLS] 토큰 (첫 번째 토큰)의 임베딩을 사용
    cls_embeddings = outputs.last_hidden_state[:, 0, :]
    
    cls_embeddings = F.normalize(cls_embeddings, p=2, dim=1)
    
    return cls_embeddings

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # --- 1. 모델 로드 ---
    print(f"Loading model and tokenizer for {MODEL_NAME}...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)
        model = AutoModel.from_pretrained(MODEL_NAME).to(device)
        model.eval()
    except Exception as e:
        print(f"Error loading model: {e}")
        print("This script requires 'transformers' and 'torch'.")
        print("Please install them: pip install transformers torch pandas")
        return

    # --- 2. CSV 데이터 로드 ---
    print(f"Loading {CSV_FILE}...")
    try:
        df = pd.read_csv(CSV_FILE)
        df.rename(columns={'Unnamed: 0': 'smiles'}, inplace=True)
    except FileNotFoundError:
        print(f"Error: {CSV_FILE} not found.")
        return

    # 유효한 고유 SMILES 목록 추출
    unique_smiles = df['smiles'].dropna().unique()
    print(f"Found {len(unique_smiles)} total unique SMILES strings.")
    
    # --- 3. 샘플링 및 프롬프트 생성 ---
    sample_size = min(SAMPLE_SIZE, len(unique_smiles))
    print(f"Randomly sampling {sample_size} compounds for analysis...")
    sampled_smiles = np.random.choice(unique_smiles, sample_size, replace=False)
    
    # "Simple Prompt" 사용 (IUPAC 제외, 핵심인 SMILES만 테스트)
    
    prompts = [f"{s}" for s in sampled_smiles]

    # --- 4. 모든 임베딩 생성 (배치 처리) ---
    embeddings = []
    batch_size = 128 # 이 스크립트 실행용 배치 크기
    
    print("Generating embeddings for all sampled prompts (using [CLS] token)...")
    for i in tqdm(range(0, len(prompts), batch_size), desc="Generating Embeddings"):
        batch_prompts = prompts[i:i+batch_size]
        batch_embeddings = get_cls_token_embeddings(batch_prompts, model, tokenizer)
        embeddings.append(batch_embeddings)
        
    embeddings_tensor = torch.cat(embeddings, dim=0)
    print(f"Generated {embeddings_tensor.shape[0]} embeddings.")

    # --- 5. All-vs-All 유사도 계산 ---
    print("Calculating all-vs-all similarity matrix...")
    # [N, 768] @ [768, N] -> [N, N]
    similarity_matrix = torch.mm(embeddings_tensor, embeddings_tensor.t())
    
    # 대각선 (자기 자신과의 유사도 = 1.0)을 제외한 값들만 분석
    off_diagonal_mask = ~torch.eye(sample_size, dtype=torch.bool, device=device)
    off_diagonal_values = similarity_matrix[off_diagonal_mask]
    
    mean_sim = off_diagonal_values.mean().item()
    max_sim = off_diagonal_values.max().item()
    min_sim = off_diagonal_values.min().item()
    std_sim = off_diagonal_values.std().item()

    print("\n" + "="*80)
    print(f"Embedding Distinctiveness Analysis (N={sample_size}, using [CLS] Token)")
    print("="*80)
    print(f"  Mean Similarity (Avg):   {mean_sim:.4f}")
    print(f"  Std Deviation (Spread):  {std_sim:.4f}")
    print("\n" + "-"*80)
    print(f"  Max Similarity (Most Similar Pair):  {max_sim:.4f}")
    print(f"  Min Similarity (Most Different Pair):{min_sim:.4f}")
    print("="*80)
    
    if mean_sim > 0.9:
        print("\n❌ CATASTROPHIC FAILURE: The average similarity is > 0.9.")
        print("The [CLS] token is ignoring the SMILES code and only embedding the template.")
    elif mean_sim > 0.7:
        print("\n⚠️ WARNING: The average similarity is very high.")
        print("The embedding space is not very distinct.")
    else:
        print("\n✅ SUCCESS: The embeddings appear distinct on average.")

if __name__ == "__main__":
    main()