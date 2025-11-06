#!/usr/bin/env python3
"""
Compare Original Diffusion Policy vs Method 1
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Paths to results
method1_dir = Path("data/outputs/2025.10.31/18.13.53_train_method1_staged_unet_hybrid_square_image")
baseline_dir = Path("data/outputs")  # Update with your baseline run directory

def load_logs(log_file):
    """Load training logs from json file"""
    data = []
    with open(log_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def analyze_method1():
    """Analyze Method 1 results"""
    print("="*60)
    print("METHOD 1 RESULTS")
    print("="*60)
    
    results = {}
    for stage_idx in [0, 1, 2]:  # Add more if you trained more stages
        log_file = method1_dir / f"logs_stage_{stage_idx}.json.txt"
        if not log_file.exists():
            continue
            
        data = load_logs(log_file)
        initial_loss = data[0]['train_loss_avg']
        final_loss = data[-1]['train_loss_avg']
        final_val_loss = data[-1]['val_loss_avg']
        
        results[stage_idx] = {
            'initial_train': initial_loss,
            'final_train': final_loss,
            'final_val': final_val_loss
        }
        
        print(f"\nStage {stage_idx}:")
        print(f"  Initial train loss: {initial_loss:.6f}")
        print(f"  Final train loss:   {final_loss:.6f}")
        print(f"  Final val loss:     {final_val_loss:.6f}")
        print(f"  Improvement:        {(1 - final_loss/initial_loss)*100:.1f}%")
    
    # Average across stages
    avg_final_train = np.mean([r['final_train'] for r in results.values()])
    avg_final_val = np.mean([r['final_val'] for r in results.values()])
    
    print(f"\nAverage across stages:")
    print(f"  Final train loss: {avg_final_train:.6f}")
    print(f"  Final val loss:   {avg_final_val:.6f}")
    
    return results

def analyze_baseline(baseline_log_file):
    """Analyze baseline Diffusion Policy results"""
    print("\n" + "="*60)
    print("BASELINE DIFFUSION POLICY RESULTS")
    print("="*60)
    
    if not baseline_log_file.exists():
        print("Baseline not trained yet!")
        return None
    
    data = load_logs(baseline_log_file)
    initial_loss = data[0]['train_loss_avg']
    final_loss = data[-1]['train_loss_avg']
    final_val_loss = data[-1]['val_loss_avg']
    
    print(f"\nBaseline (Original DP):")
    print(f"  Initial train loss: {initial_loss:.6f}")
    print(f"  Final train loss:   {final_loss:.6f}")
    print(f"  Final val loss:     {final_val_loss:.6f}")
    print(f"  Improvement:        {(1 - final_loss/initial_loss)*100:.1f}%")
    
    return {
        'initial_train': initial_loss,
        'final_train': final_loss,
        'final_val': final_val_loss
    }

def plot_comparison(method1_results, baseline_results):
    """Create comparison plots"""
    
    if baseline_results is None:
        print("\nSkipping plots - baseline not available")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Method 1 vs Original Diffusion Policy', fontsize=16, fontweight='bold')
    
    # Plot 1: Final losses by stage
    ax = axes[0]
    stages = list(method1_results.keys())
    method1_train = [method1_results[s]['final_train'] for s in stages]
    method1_val = [method1_results[s]['final_val'] for s in stages]
    
    x = np.arange(len(stages))
    width = 0.35
    
    ax.bar(x - width/2, method1_train, width, label='Method 1 Train', alpha=0.8)
    ax.bar(x + width/2, method1_val, width, label='Method 1 Val', alpha=0.8)
    
    # Add baseline as horizontal line
    ax.axhline(y=baseline_results['final_train'], color='r', linestyle='--', 
               label='Baseline Train', linewidth=2)
    ax.axhline(y=baseline_results['final_val'], color='orange', linestyle='--', 
               label='Baseline Val', linewidth=2)
    
    ax.set_xlabel('Stage')
    ax.set_ylabel('Final Loss (log scale)')
    ax.set_title('Final Loss Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels([f'Stage {s}' for s in stages])
    ax.legend()
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Summary comparison
    ax = axes[1]
    methods = ['Baseline\n(Original DP)', 'Method 1\nStage 0', 'Method 1\nStage 1+\n(avg)']
    
    if len(stages) > 1:
        later_stages = [s for s in stages if s > 0]
        method1_later_avg = np.mean([method1_results[s]['final_train'] for s in later_stages])
    else:
        method1_later_avg = method1_results[0]['final_train']
    
    train_losses = [
        baseline_results['final_train'],
        method1_results[0]['final_train'],
        method1_later_avg
    ]
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
    bars = ax.bar(methods, train_losses, color=colors, alpha=0.8)
    
    ax.set_ylabel('Final Training Loss')
    ax.set_title('Overall Performance Comparison')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.4f}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    
    # Save plot
    output_path = method1_dir / "method_comparison.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nComparison plot saved to: {output_path}")
    
    plt.show()

def compare_metrics():
    """Compare key metrics"""
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    
    print("\n📊 Metrics to Consider:")
    print("\n1. Training Loss:")
    print("   - Lower is better")
    print("   - Method 1 stages 1+ should be significantly lower")
    
    print("\n2. Validation Loss:")
    print("   - Lower is better")
    print("   - Check for overfitting (train-val gap)")
    
    print("\n3. Model Size:")
    print("   - Baseline: 1 model (~1GB)")
    print("   - Method 1: 16 models (~16GB)")
    
    print("\n4. Training Time:")
    print("   - Baseline: ~90 minutes")
    print("   - Method 1: ~24 hours (16 stages)")
    
    print("\n5. Inference Speed:")
    print("   - Baseline: 100 forward passes")
    print("   - Method 1: 1,600 forward passes (16x slower)")
    
    print("\n6. Interpretability:")
    print("   - Baseline: Single model (black box)")
    print("   - Method 1: Modular stages (easier to debug)")
    
    print("\n⚠️  Note: Most important is TASK PERFORMANCE!")
    print("   Run environment evaluation to compare:")
    print("   - Success rate")
    print("   - Trajectory quality")
    print("   - Action smoothness")

if __name__ == "__main__":
    # Analyze Method 1
    method1_results = analyze_method1()
    
    # Analyze baseline (update path when trained)
    print("\n⚠️  Update 'baseline_dir' in script with your baseline training output!")
    print("For now, showing Method 1 results only.\n")
    
    # If you have baseline, uncomment and update path:
    # baseline_log = baseline_dir / "logs.json.txt"
    # baseline_results = analyze_baseline(baseline_log)
    # plot_comparison(method1_results, baseline_results)
    
    baseline_results = None
    
    # Summary
    compare_metrics()
    
    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    print("1. Train baseline: python train.py --config-name=train_diffusion_unet_hybrid_workspace")
    print("2. Update 'baseline_dir' in this script")
    print("3. Run this script again for full comparison")
    print("4. Run environment evaluation for both methods")

