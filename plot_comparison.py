#!/usr/bin/env python3
"""
Generate comparison plots for Method 1 vs Diffusion Policy
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import matplotlib.patches as mpatches

def load_json_logs(filepath):
    """Load JSON logs from a file (one JSON object per line)"""
    logs = []
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    logs.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return logs

def extract_metrics(logs, train_key='train_loss_avg', val_key='val_loss_avg'):
    """Extract training and validation metrics per epoch"""
    epochs = []
    train_losses = []
    val_losses = []
    
    for log in logs:
        if 'epoch' in log:
            epochs.append(log['epoch'])
            
            # Try to get train loss
            if train_key in log:
                train_losses.append(log[train_key])
            elif 'train_loss' in log:
                train_losses.append(log['train_loss'])
            else:
                train_losses.append(None)
            
            # Try to get val loss
            if val_key in log:
                val_losses.append(log[val_key])
            elif 'val_loss' in log:
                val_losses.append(log['val_loss'])
            else:
                val_losses.append(None)
    
    # Filter out None values
    valid_indices = [i for i, (t, v) in enumerate(zip(train_losses, val_losses)) if t is not None and v is not None]
    epochs = [epochs[i] for i in valid_indices]
    train_losses = [train_losses[i] for i in valid_indices]
    val_losses = [val_losses[i] for i in valid_indices]
    
    return epochs, train_losses, val_losses

def main():
    # Load data
    print("Loading data...")
    
    # Latest diffusion policy
    diffusion_path = Path("data/outputs/2025.11.06/04.20.22_train_diffusion_unet_hybrid_square_image/logs.json.txt")
    diffusion_logs = load_json_logs(diffusion_path)
    
    # Method 1 stages
    method1_stage0_path = Path("data/outputs/2025.10.31/18.13.53_train_method1_staged_unet_hybrid_square_image/logs_stage_0.json.txt")
    method1_stage1_path = Path("data/outputs/2025.10.31/18.13.53_train_method1_staged_unet_hybrid_square_image/logs_stage_1.json.txt")
    method1_stage2_path = Path("data/outputs/2025.10.31/18.13.53_train_method1_staged_unet_hybrid_square_image/logs_stage_2.json.txt")
    
    method1_stage0_logs = load_json_logs(method1_stage0_path)
    method1_stage1_logs = load_json_logs(method1_stage1_path)
    method1_stage2_logs = load_json_logs(method1_stage2_path)
    
    # Extract metrics
    print("Extracting metrics...")
    
    diff_epochs, diff_train, diff_val = extract_metrics(diffusion_logs, 'train_loss', 'val_loss')
    m1_s0_epochs, m1_s0_train, m1_s0_val = extract_metrics(method1_stage0_logs, 'train_loss_avg', 'val_loss_avg')
    m1_s1_epochs, m1_s1_train, m1_s1_val = extract_metrics(method1_stage1_logs, 'train_loss_avg', 'val_loss_avg')
    m1_s2_epochs, m1_s2_train, m1_s2_val = extract_metrics(method1_stage2_logs, 'train_loss_avg', 'val_loss_avg')
    
    # Normalize diffusion losses by horizon (16)
    diff_train_norm = [x / 16.0 for x in diff_train]
    diff_val_norm = [x / 16.0 for x in diff_val]
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    
    # Plot 1: Training Loss Comparison
    ax1 = plt.subplot(2, 2, 1)
    ax1.plot(diff_epochs, diff_train_norm, label='Diffusion Policy (normalized)', 
             linewidth=2, color='#1f77b4', linestyle='-', alpha=0.8)
    ax1.plot(m1_s0_epochs, m1_s0_train, label='Method 1 Stage 0', 
             linewidth=2, color='#ff7f0e', linestyle='--', alpha=0.8)
    ax1.plot(m1_s1_epochs, m1_s1_train, label='Method 1 Stage 1', 
             linewidth=2, color='#2ca02c', linestyle='--', alpha=0.8)
    ax1.plot(m1_s2_epochs, m1_s2_train, label='Method 1 Stage 2', 
             linewidth=2, color='#d62728', linestyle='--', alpha=0.8)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss (per action step)', fontsize=12)
    ax1.set_title('Training Loss Comparison', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2: Validation Loss Comparison
    ax2 = plt.subplot(2, 2, 2)
    ax2.plot(diff_epochs, diff_val_norm, label='Diffusion Policy (normalized)', 
             linewidth=2, color='#1f77b4', linestyle='-', alpha=0.8)
    ax2.plot(m1_s0_epochs, m1_s0_val, label='Method 1 Stage 0', 
             linewidth=2, color='#ff7f0e', linestyle='--', alpha=0.8)
    ax2.plot(m1_s1_epochs, m1_s1_val, label='Method 1 Stage 1', 
             linewidth=2, color='#2ca02c', linestyle='--', alpha=0.8)
    ax2.plot(m1_s2_epochs, m1_s2_val, label='Method 1 Stage 2', 
             linewidth=2, color='#d62728', linestyle='--', alpha=0.8)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation Loss (per action step)', fontsize=12)
    ax2.set_title('Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_yscale('log')
    
    # Plot 3: Final Values Bar Chart
    ax3 = plt.subplot(2, 2, 3)
    
    # Get final values
    diff_final_train = diff_train_norm[-1] if diff_train_norm else 0
    diff_final_val = diff_val_norm[-1] if diff_val_norm else 0
    m1_s0_final_train = m1_s0_train[-1] if m1_s0_train else 0
    m1_s0_final_val = m1_s0_val[-1] if m1_s0_val else 0
    m1_s1_final_train = m1_s1_train[-1] if m1_s1_train else 0
    m1_s1_final_val = m1_s1_val[-1] if m1_s1_val else 0
    m1_s2_final_train = m1_s2_train[-1] if m1_s2_train else 0
    m1_s2_final_val = m1_s2_val[-1] if m1_s2_val else 0
    
    categories = ['Diffusion\n(normalized)', 'Method 1\nStage 0', 'Method 1\nStage 1', 'Method 1\nStage 2']
    train_values = [diff_final_train, m1_s0_final_train, m1_s1_final_train, m1_s2_final_train]
    val_values = [diff_final_val, m1_s0_final_val, m1_s1_final_val, m1_s2_final_val]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, train_values, width, label='Training Loss', color='#3498db', alpha=0.8)
    bars2 = ax3.bar(x + width/2, val_values, width, label='Validation Loss', color='#e74c3c', alpha=0.8)
    
    ax3.set_ylabel('Loss (per action step)', fontsize=12)
    ax3.set_title('Final Loss Values (Epoch 149)', fontsize=14, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(categories, fontsize=10)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.set_yscale('log')
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}',
                   ha='center', va='bottom', fontsize=8)
    
    # Plot 4: Method 1 Stage Progression
    ax4 = plt.subplot(2, 2, 4)
    
    # Combine all Method 1 stages with offset epochs
    # Stage 0: epochs 0-49
    # Stage 1: epochs 50-99 (offset by 50)
    # Stage 2: epochs 100-149 (offset by 100)
    
    m1_s0_epochs_offset = m1_s0_epochs
    m1_s1_epochs_offset = [e + 50 for e in m1_s1_epochs]
    m1_s2_epochs_offset = [e + 100 for e in m1_s2_epochs]
    
    ax4.plot(m1_s0_epochs_offset, m1_s0_val, label='Stage 0 (action[0])', 
             linewidth=2, color='#ff7f0e', linestyle='-', alpha=0.8)
    ax4.plot(m1_s1_epochs_offset, m1_s1_val, label='Stage 1 (action[1])', 
             linewidth=2, color='#2ca02c', linestyle='-', alpha=0.8)
    ax4.plot(m1_s2_epochs_offset, m1_s2_val, label='Stage 2 (action[2])', 
             linewidth=2, color='#d62728', linestyle='-', alpha=0.8)
    
    # Add vertical lines to separate stages
    ax4.axvline(x=50, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax4.axvline(x=100, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax4.text(25, ax4.get_ylim()[1] * 0.9, 'Stage 0', ha='center', fontsize=10, 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    ax4.text(75, ax4.get_ylim()[1] * 0.9, 'Stage 1', ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
    ax4.text(125, ax4.get_ylim()[1] * 0.9, 'Stage 2', ha='center', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.5))
    
    ax4.set_xlabel('Total Training Epochs', fontsize=12)
    ax4.set_ylabel('Validation Loss', fontsize=12)
    ax4.set_title('Method 1 Stage Progression', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')
    
    plt.tight_layout()
    
    # Save figure
    output_path = Path("training_comparison_figures.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✅ Saved comparison figures to: {output_path}")
    
    # Also create a focused comparison plot
    fig2, (ax5, ax6) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Focused: Diffusion vs Method 1 Mature Stages
    ax5.plot(diff_epochs, diff_val_norm, label='Diffusion Policy', 
             linewidth=3, color='#1f77b4', linestyle='-', alpha=0.9)
    ax5.plot(m1_s1_epochs, m1_s1_val, label='Method 1 Stage 1', 
             linewidth=2.5, color='#2ca02c', linestyle='--', alpha=0.9)
    ax5.plot(m1_s2_epochs, m1_s2_val, label='Method 1 Stage 2', 
             linewidth=2.5, color='#d62728', linestyle='--', alpha=0.9)
    ax5.set_xlabel('Epoch', fontsize=12)
    ax5.set_ylabel('Validation Loss (per action step)', fontsize=12)
    ax5.set_title('Diffusion vs Method 1 Mature Stages', fontsize=14, fontweight='bold')
    ax5.legend(fontsize=11)
    ax5.grid(True, alpha=0.3)
    ax5.set_yscale('log')
    
    # Final values comparison
    categories_focused = ['Diffusion\nPolicy', 'Method 1\nStage 1', 'Method 1\nStage 2']
    val_focused = [diff_final_val, m1_s1_final_val, m1_s2_final_val]
    colors_focused = ['#1f77b4', '#2ca02c', '#d62728']
    
    bars = ax6.bar(categories_focused, val_focused, color=colors_focused, alpha=0.8, width=0.6)
    ax6.set_ylabel('Final Validation Loss (per action step)', fontsize=12)
    ax6.set_title('Final Validation Loss Comparison', fontsize=14, fontweight='bold')
    ax6.grid(True, alpha=0.3, axis='y')
    ax6.set_yscale('log')
    
    # Add value labels
    for bar, val in zip(bars, val_focused):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height,
               f'{val:.4f}',
               ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Add improvement percentages
    improvement_s1 = ((diff_final_val - m1_s1_final_val) / diff_final_val) * 100
    improvement_s2 = ((diff_final_val - m1_s2_final_val) / diff_final_val) * 100
    
    ax6.text(1, m1_s1_final_val * 1.3, f'{improvement_s1:.1f}% better', 
            ha='center', fontsize=10, fontweight='bold', color='#2ca02c')
    ax6.text(2, m1_s2_final_val * 1.3, f'{improvement_s2:.1f}% better', 
            ha='center', fontsize=10, fontweight='bold', color='#d62728')
    
    plt.tight_layout()
    
    output_path2 = Path("focused_comparison.png")
    plt.savefig(output_path2, dpi=300, bbox_inches='tight')
    print(f"✅ Saved focused comparison to: {output_path2}")
    
    plt.show()
    print("\n📊 Figures generated successfully!")

if __name__ == '__main__':
    main()

