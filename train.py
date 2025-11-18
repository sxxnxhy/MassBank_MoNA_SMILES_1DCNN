"""
Training script for MassBank CLIP-style Zero-Shot Retrieval (ZSR).
"""
import os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from torch.amp import autocast, GradScaler
import numpy as np
from tqdm import tqdm
from pathlib import Path
import time

import config
from dataset import prepare_dataloaders
from model import CLIPModel # Import our new main model

@torch.no_grad()
def validate_zero_shot_retrieval(model, val_loader, device):
    """
    Performs the Zero-Shot Retrieval (ZSR) task.
    This is our *main* evaluation metric.
    """
    model.eval()
    print("Running Zero-Shot Retrieval (ZSR) evaluation...")
    
    all_spec_embeds = []
    all_text_embeds = []
    
    # 1. Encode all spectra and all text from the *unseen* test set
    for batch in tqdm(val_loader, desc="Encoding ZSR test set"):
        spectrum = batch['spectrum'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        # Use autocast for validation too (inference is faster)
        with autocast('cuda'):
            spec_embeds = model.ms_encoder(spectrum)
            text_embeds = model.text_encoder(input_ids, attention_mask)
        
        all_spec_embeds.append(spec_embeds)
        all_text_embeds.append(text_embeds)
    
    all_spec_embeds = torch.cat(all_spec_embeds, dim=0)
    all_text_embeds = torch.cat(all_text_embeds, dim=0)
    
    num_test_samples = all_spec_embeds.shape[0]
    
    # 2. Calculate the N x N similarity matrix
    # [N, 768] @ [768, N] -> [N, N]
    sim_matrix = all_spec_embeds @ all_text_embeds.T
    
    # 3. Create ground truth (diagonal)
    ground_truth = torch.arange(num_test_samples, device=device, dtype=torch.long)
    
    # 4. Calculate Retrieval Accuracy @ K
    # Get the top K predictions for each spectrum (query)
    # We check if the correct text index is in the top K indices
    
    # topk returns (values, indices)
    top10_indices = torch.topk(sim_matrix, k=10, dim=1)[1] # [N, 10]
    top5_indices = top10_indices[:, :5] # [N, 5]
    top1_indices = top10_indices[:, :1] # [N, 1]
    
    # Check if the correct index (ground_truth) is present in the top K
    # (ground_truth.view(-1, 1) makes it [N, 1] for broadcasting)
    acc_at_1 = (top1_indices == ground_truth.view(-1, 1)).any(dim=1).float().mean()
    acc_at_5 = (top5_indices == ground_truth.view(-1, 1)).any(dim=1).float().mean()
    acc_at_10 = (top10_indices == ground_truth.view(-1, 1)).any(dim=1).float().mean()
    
    metrics = {
        'R@1': acc_at_1.item(),
        'R@5': acc_at_5.item(),
        'R@10': acc_at_10.item()
    }
    
    return metrics

def train_one_epoch(model, train_loader, optimizer, scheduler, scaler, device, epoch):
    """Train for one epoch with mixed precision."""
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch in pbar:
        spectrum = batch['spectrum'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass with autocast (FP16)
        with autocast('cuda'):
            loss = model(spectrum, input_ids, attention_mask)
        
        # Backward pass with gradient scaling
        scaler.scale(loss).backward()
        
        # Gradient clipping (unscale first for proper clipping)
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        # Optimizer step with scaler
        scaler.step(optimizer)
        scaler.update()
        
        # Step scheduler (if it's a per-step scheduler, e.g., CosineWarmup)
        # scheduler.step() 
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f"{loss.item():.4f}"})
    
    # Step scheduler (if it's a per-epoch scheduler)
    if scheduler is not None:
        scheduler.step()
    
    avg_loss = total_loss / len(train_loader)
    return avg_loss

def main():
    print("="*80)
    print("Training MassBank CLIP for Zero-Shot Retrieval")
    print("="*80)
    
    device = torch.device(config.DEVICE if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice: {device}")
    
    Path(config.CHECKPOINT_DIR).mkdir(exist_ok=True)
    Path(config.LOG_DIR).mkdir(exist_ok=True)
    
    # Load data
    print("\nLoading data...")
    train_loader, val_loader = prepare_dataloaders()
    if train_loader is None:
        return
        
    print(f"Train batches: {len(train_loader)}, Test (ZSR) batches: {len(val_loader)}")
    
    # Create model
    print("\nCreating model...")
    model = CLIPModel().to(device)
    
    print(f"\nModel parameters (Trainable): {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
# --- [차등 학습률(Differential LR) 설정 시작] ---
    
    # 1. 그룹: 사전 훈련된 ChemBERTa 본체 (낮은 LR 적용)
    #    (이 파라미터들은 이미 지식을 갖고 있으므로 살짝만 튜닝)
    bert_params = model.text_encoder.bert.parameters()
    
    # 2. 그룹: 랜덤 초기화된 나머지 부분 (높은 LR 적용)
    #    (이 파라미터들은 처음부터 배워야 하므로 더 빨리 학습)
    encoder_params = list(model.ms_encoder.parameters()) + \
                     list(model.text_encoder.projection.parameters()) + \
                     [model.logit_scale] # logit_scale도 학습 대상
    
    # 3. 파이토치 옵티마이저에 파라미터 그룹 전달
    param_groups = [
        {'params': bert_params, 'lr': config.LR_BERT},
        {'params': encoder_params, 'lr': config.LR_ENCODER}
    ]

    # Optimizer and scheduler
    optimizer = optim.AdamW(
        param_groups,
        # 'lr'은 이제 param_groups에서 개별 정의되므로 여기서 삭제
        weight_decay=config.WEIGHT_DECAY
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.NUM_EPOCHS,
        eta_min=config.LR_BERT * 0.1 
    )
    
    # Example: Cosine scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config.NUM_EPOCHS,
        eta_min=1e-7 # A bit lower than 1e-6
    )
    
    # GradScaler for mixed precision training
    scaler = GradScaler('cuda')
    
    # Tensorboard
    writer = SummaryWriter(config.LOG_DIR)
    
    print(f"\nTraining for {config.NUM_EPOCHS} epochs...")
    print("="*80)
    
    best_r1 = 0.0
    best_epoch = 0
    
    for epoch in range(1, config.NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.NUM_EPOCHS}")
        print("-"*80)
        start_time = time.time()
        
        # Train
        train_loss = train_one_epoch(
            model, train_loader, optimizer, scheduler, scaler, device, epoch
        )
        
        # Validate (Zero-Shot Retrieval)
        val_metrics = validate_zero_shot_retrieval(model, val_loader, device)
        
        epoch_time = time.time() - start_time
        print(f"Epoch time: {epoch_time:.2f}s")
        
        # Log to tensorboard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Val/R@1', val_metrics['R@1'], epoch)
        writer.add_scalar('Val/R@5', val_metrics['R@5'], epoch)
        writer.add_scalar('Val/R@10', val_metrics['R@10'], epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        # Print metrics
        print(f"\nTrain Loss: {train_loss:.4f}")
        print(f"  Val R@1: {val_metrics['R@1']:.4f}")
        print(f"  Val R@5: {val_metrics['R@5']:.4f}")
        print(f"  Val R@10: {val_metrics['R@10']:.4f}")
        
        # Save best model based on R@1 (Retrieval @ 1)
        if val_metrics['R@1'] > best_r1:
            best_r1 = val_metrics['R@1']
            best_epoch = epoch
            
            checkpoint_path = Path(config.CHECKPOINT_DIR) / 'best_model.pt'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'val_metrics': val_metrics
            }, checkpoint_path)
            
            print(f"\n✓ Best model saved (R@1: {best_r1:.4f})")
    
    writer.close()
    
    print("\n" + "="*80)
    print("✅ TRAINING COMPLETE!")
    print("="*80)
    print(f"\nBest R@1: {best_r1:.4f} (at epoch {best_epoch})")
    print(f"Model saved to: {config.CHECKPOINT_DIR}/best_model.pt")
    print(f"TensorBoard logs: {config.LOG_DIR}")
    print("="*80)

if __name__ == '__main__':
    main()