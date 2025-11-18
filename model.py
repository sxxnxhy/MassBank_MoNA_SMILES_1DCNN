"""
Model file for MassBank CLIP-style Zero-Shot Retrieval (ZSR).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
import config
import numpy as np

class SpectralAttention(nn.Module):
    """Self-attention for focusing on important spectral peaks. (Unchanged)"""
    def __init__(self, in_channels):
        super().__init__()
        self.query = nn.Conv1d(in_channels, in_channels // 8, 1)
        self.key = nn.Conv1d(in_channels, in_channels // 8, 1)
        self.value = nn.Conv1d(in_channels, in_channels, 1)
        self.gamma = nn.Parameter(torch.zeros(1))
        
    def forward(self, x):
        batch_size, C, length = x.size()
        proj_query = self.query(x).view(batch_size, -1, length).permute(0, 2, 1)
        proj_key = self.key(x).view(batch_size, -1, length)
        proj_value = self.value(x).view(batch_size, -1, length)
        energy = torch.bmm(proj_query, proj_key)
        attention = F.softmax(energy, dim=-1)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = self.gamma * out + x
        return out

class MSEncoder(nn.Module):
    """
    1D CNN Encoder for MS Spectra.
    Takes a [N, 1, 4096] vector and maps it to [N, 768].
    """
    def __init__(self, encoder_config, embedding_dim):
        super().__init__()
        layers = []
        in_channels = encoder_config['input_channels']
        for out_channels, kernel_size, pool_size in zip(
            encoder_config['channels'],
            encoder_config['kernel_sizes'],
            encoder_config['pool_sizes']
        ):
            layers.append(nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size//2))
            layers.append(nn.BatchNorm1d(out_channels))
            layers.append(nn.ReLU())
            layers.append(nn.MaxPool1d(pool_size))
            layers.append(nn.Dropout(encoder_config['dropout']))
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*layers)
        final_channels = encoder_config['channels'][-1]
        self.attention = SpectralAttention(final_channels)
        
        # Calculate flattened size
        test_input = torch.zeros(1, encoder_config['input_channels'], config.COMMON_LENGTH)
        test_output = self.attention(self.conv_layers(test_input))
        flattened_size = test_output.view(1, -1).shape[1]
        
        # Projection head (maps CNN features to the shared 768-dim space)
        self.projection = nn.Sequential(
            nn.Linear(flattened_size, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.ReLU(),
            nn.Dropout(encoder_config['dropout']),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )
        
    def forward(self, x):
        x = self.conv_layers(x)
        x = self.attention(x)
        x = x.view(x.size(0), -1)
        x = self.projection(x)
        # L2 normalization is critical for cosine similarity in CLIP
        x = F.normalize(x, p=2, dim=1)
        return x

class TextEncoder(nn.Module):
    """
    Text Encoder (SciBERT) for SMILES strings.
    Takes [N, 128] token IDs and maps to [N, 768].
    """
    def __init__(self, model_name, embedding_dim):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        
        # We need to fine-tune BERT to learn the "language" of SMILES
        if config.TEXT_ENCODER['freeze_bert']:
            for param in self.bert.parameters():
                param.requires_grad = False
        
        bert_dim = self.bert.config.hidden_size
        
        # Simple projection head (maps [CLS] token to the shared 768-dim space)
        self.projection = nn.Sequential(
            nn.Linear(bert_dim, embedding_dim * 2),
            nn.ReLU(),
            nn.Linear(embedding_dim * 2, embedding_dim)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # --- Mean Pooling Start ---
        token_embeddings = outputs.last_hidden_state
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        
        # [CLS], [SEP] 등 스페셜 토큰 제외하고 순수 토큰만 풀링 (선택적이지만 권장)
        # input_mask_expanded[:, 0, :] = 0 
        
        sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
        sum_mask = input_mask_expanded.sum(1)
        
        # 0으로 나누는 것 방지 (1e-9)
        mean_pooled_embedding = sum_embeddings / (sum_mask + 1e-9)
        # --- Mean Pooling End ---
        
        projected = self.projection(mean_pooled_embedding)
        x = F.normalize(projected, p=2, dim=1)
        return x

class CLIPModel(nn.Module):
    """
    Main model that combines the MS Encoder and Text Encoder.
    """
    def __init__(self):
        super().__init__()
        self.ms_encoder = MSEncoder(config.MS_ENCODER, config.EMBEDDING_DIM)
        self.text_encoder = TextEncoder(
            config.TEXT_ENCODER['model_name'],
            config.EMBEDDING_DIM
        )
        # The trainable temperature parameter from the CLIP paper
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / config.TEMPERATURE))

    def forward(self, spectrum, input_ids, attention_mask):
        # Encode both modalities
        spec_embeds = self.ms_encoder(spectrum)
        text_embeds = self.text_encoder(input_ids, attention_mask)
        
        # --- InfoNCE Loss Calculation ---
        
        # Get batch size
        batch_size = spec_embeds.shape[0]
        
        # Calculate cosine similarity matrix (logits)
        # [N_spec, 768] @ [768, N_text] -> [N_spec, N_text] (e.g., [64, 64])
        logits_per_spec = (spec_embeds @ text_embeds.T) * self.logit_scale.exp()
        logits_per_text = logits_per_spec.T
        
        # Create the ground truth labels (simple identity matrix)
        # The correct pair is (spec_i, text_i), which is the diagonal
        labels = torch.arange(batch_size, device=config.DEVICE, dtype=torch.long)
        
        # Calculate loss (symmetric cross-entropy)
        loss_spec = F.cross_entropy(logits_per_spec, labels)
        loss_text = F.cross_entropy(logits_per_text, labels)
        
        loss = (loss_spec + loss_text) / 2
        
        return loss