"""
Configuration for MassBank Zero-Shot Retrieval (ZSR)
using a CLIP-style contrastive learning approach.
"""

# --- Data Source ---
MASSBANK_FILE = "data_preprocess_MassBank/massbank_preprocessed.parquet" # The file from dataset_parser.py
MONA_FILE = "data_preprocess_MoNA/mona_preprocessed.parquet"     # The file from dataset_parser.py

# --- Zero-Shot Setup ---
# We must split by *compound*, not by random sample, to ensure
# the test set is truly "zero-shot".
TRAIN_TEST_SPLIT_RATIO = 0.8  # 80% of compounds for training, 20% for testing
RANDOM_SEED = 42

# --- Preprocessing (Based on analyze_parquet.py output) ---
COMMON_LENGTH = 1024     
MS_X_MIN = 29.0           
MS_X_MAX = 1421.0         

# --- Model Architecture ---
EMBEDDING_DIM = 768       # Shared embedding space (must match TextEncoder)

# MS Encoder (1D CNN)
MS_ENCODER = {
    'input_channels': 1,
    'channels': [32, 64, 128, 256],  # Simplified model
    'kernel_sizes': [7, 5, 3, 3],
    'pool_sizes': [4, 4, 4, 4],
    'dropout': 0.5
}

# loss temperature
TEMPERATURE = 0.07


# # # Text Encoder (SciBERT)
# TEXT_ENCODER = {
#     'model_name': 'allenai/scibert_scivocab_cased',
#     'max_length': 256,  
#     'freeze_bert': False 
# }

# # --- Training (CLIP-style) ---
# BATCH_SIZE = 128
# NUM_EPOCHS = 5000
# LEARNING_RATE = 1e-5
# WEIGHT_DECAY = 1e-3


# # --- Logging ---
# CHECKPOINT_DIR = './models_massbank'
# LOG_DIR = './logs_massbank'

# # --- Device ---
# DEVICE = 'cuda:0'



# SciBERT Frozen

# Text Encoder (SciBERT)
TEXT_ENCODER = {
    'model_name': 'seyonec/PubChem10M_SMILES_BPE_450k',
    'max_length': 364,  
    'freeze_bert': False
}

# --- Training (CLIP-style) ---
BATCH_SIZE = 128
NUM_EPOCHS = 500
WEIGHT_DECAY = 1e-3

LR_BERT = 1e-5            
LR_ENCODER = 1e-3

# --- Logging ---
CHECKPOINT_DIR = './models_massbank'
LOG_DIR = './logs_massbank'

# --- Device ---
DEVICE = 'cuda:0'