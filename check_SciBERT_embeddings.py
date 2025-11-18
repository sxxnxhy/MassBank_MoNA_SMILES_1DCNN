import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel

def get_mean_pooled_embeddings(texts, model, tokenizer):
    """
    Gets text embeddings using MEAN POOLING, not [CLS].
    This is the critical change.
    """
    
    # Tokenize
    inputs = tokenizer(
        texts,
        padding='max_length', # Must pad to max_length for correct averaging
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )
    
    # Get embeddings
    with torch.no_grad():
        outputs = model(**inputs)
    
    # --- Mean Pooling Logic ---
    # 1. Get the last hidden state (all token embeddings)
    last_hidden_state = outputs.last_hidden_state # [Batch, SeqLen, Dim]
    
    # 2. Get the attention mask (1 for real tokens, 0 for padding)
    attention_mask = inputs['attention_mask'] # [Batch, SeqLen]
    
    # 3. Mask out padding tokens
    mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size())
    sum_embeddings = torch.sum(last_hidden_state * mask_expanded, 1)
    
    # 4. Get the true length of each sequence (count non-pad tokens)
    sum_mask = torch.clamp(attention_mask.sum(1), min=1e-9)
    
    # 5. Divide sum of embeddings by true length
    mean_pooled = sum_embeddings / sum_mask.unsqueeze(-1)
    # --- End Mean Pooling Logic ---

    # L2 Normalize
    mean_pooled = F.normalize(mean_pooled, p=2, dim=1)
    
    return mean_pooled

def main():
    MODEL_NAME = "seyonec/PubChem10M_SMILES_BPE_450k"
    
    print(f"Loading model and tokenizer for {MODEL_NAME}...")
    
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, do_lower_case=False)
    model = AutoModel.from_pretrained(MODEL_NAME)
    model.eval()
    
    smiles_A = "C1(=C(N=C(C(=N1)Cl)N)N)C(=O)N=C(N)N"
    iupac_A = "InChI=1S/C4H9ClS/c1-2-6-4-3-5/h2-4H2,1H3"
    prompt_A = f"SMILES : {smiles_A}"

    smiles_B = " CC(C)CC(C(O)=O)NC(=O)C(O)C(N)Cc(c1)cccc1 "
    iupac_B = "InChI = 1S/C16H24N2O4/c1-10(2)8-13(16(21)22)18-15(20)14(19)12(17)9-11-6-4-3-5-7-11/h3-7,10,12-14,19H,8-9,17H2,1-2H3,(H,18,20)(H,21,22)"
    prompt_B = f"SMILES : {smiles_B}"

    prompts = [prompt_A, prompt_B]
    
    print("Generating embeddings...")
    embeddings = get_mean_pooled_embeddings(prompts, model, tokenizer)
    
    emb_A = embeddings[0]
    emb_B = embeddings[1]

    similarity = F.cosine_similarity(emb_A.unsqueeze(0), emb_B.unsqueeze(0)).item()

    print("\n" + "="*80)
    print("Cosine Similarity Analysis (1.0 = Identical, 0.0 = Unrelated)")
    print("="*80)
    print(f"  Embedding A (2-CEES): {emb_A[:5]}...")
    print(f"  Embedding B (from MassBank): {emb_B[:5]}...")
    print("\n" + "-"*80)
    print(f"  Similarity between A and B: {similarity:.4f}")
    print("="*80)
    
    if similarity < 0.9:
        print("\nSUCCESS: The embeddings are very different, as expected.")
    else:
        print("\nWARNING: The embeddings are surprisingly similar. This could be a problem.")

if __name__ == "__main__":
    main()