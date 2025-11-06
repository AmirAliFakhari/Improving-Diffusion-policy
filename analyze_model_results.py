#!/usr/bin/env python3
"""
Comprehensive analysis of Method 1 and Diffusion Policy model results
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys

# Paths to results
method1_dir = Path("data/outputs/2025.10.31/18.13.53_train_method1_staged_unet_hybrid_square_image")
baseline_dir = Path("data/outputs/2025.11.06/04.20.22_train_diffusion_unet_hybrid_square_image")

def load_logs(log_file):
    """Load training logs from json file"""
    data = []
    with open(log_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping malformed line in {log_file}: {e}")
    return data

def analyze_method1():
    """Analyze Method 1 results"""
    print("="*70)
    print("METHOD 1 RESULTS (Staged Training)")
    print("="*70)
    
    results = {}
    all_train_losses = {}
    all_val_losses = {}
    
    for stage_idx in [0, 1, 2]:
        log_file = method1_dir / f"logs_stage_{stage_idx}.json.txt"
        if not log_file.exists():
            print(f"⚠️  Warning: {log_file} not found!")
            continue
            
        data = load_logs(log_file)
        if len(data) == 0:
            print(f"⚠️  Warning: {log_file} is empty!")
            continue
        
        # Extract metrics
        train_losses = [d.get('train_loss_avg', d.get('train_loss', None)) for d in data if 'train_loss_avg' in d or 'train_loss' in d]
        val_losses = [d.get('val_loss_avg', d.get('val_loss', None)) for d in data if 'val_loss_avg' in d or 'val_loss' in d]
        
        if len(train_losses) == 0:
            print(f"⚠️  Warning: No training loss data found in stage {stage_idx}")
            continue
        
        initial_loss = train_losses[0] if train_losses[0] is not None else data[0].get('train_loss', 0)
        final_loss = train_losses[-1] if train_losses[-1] is not None else data[-1].get('train_loss_avg', data[-1].get('train_loss', 0))
        final_val_loss = val_losses[-1] if len(val_losses) > 0 and val_losses[-1] is not None else data[-1].get('val_loss_avg', None)
        
        min_train_loss = min([l for l in train_losses if l is not None])
        min_val_loss = min([l for l in val_losses if l is not None]) if len(val_losses) > 0 else None
        
        results[stage_idx] = {
            'initial_train': initial_loss,
            'final_train': final_loss,
            'final_val': final_val_loss,
            'min_train': min_train_loss,
            'min_val': min_val_loss,
            'epochs': len(train_losses),
            'data_points': len(data)
        }
        
        all_train_losses[stage_idx] = train_losses
        all_val_losses[stage_idx] = val_losses
        
        print(f"\n📊 Stage {stage_idx}:")
        print(f"   Epochs: {len(train_losses)}")
        print(f"   Initial train loss: {initial_loss:.6f}")
        print(f"   Final train loss:   {final_loss:.6f}")
        print(f"   Min train loss:     {min_train_loss:.6f}")
        if final_val_loss is not None:
            print(f"   Final val loss:     {final_val_loss:.6f}")
            if min_val_loss is not None:
                print(f"   Min val loss:       {min_val_loss:.6f}")
            # Check for overfitting
            train_val_gap = final_loss - final_val_loss if final_val_loss is not None else None
            if train_val_gap is not None:
                if abs(train_val_gap) > 0.01:
                    if train_val_gap > 0:
                        print(f"   ⚠️  Overfitting detected! Train loss > Val loss by {train_val_gap:.6f}")
                    else:
                        print(f"   ✅ Good generalization! Val loss < Train loss by {abs(train_val_gap):.6f}")
        print(f"   Improvement:        {(1 - final_loss/initial_loss)*100:.2f}%")
    
    # Overall analysis
    if len(results) > 0:
        print(f"\n📈 Overall Method 1 Analysis:")
        avg_final_train = np.mean([r['final_train'] for r in results.values()])
        avg_final_val = np.mean([r['final_val'] for r in results.values() if r['final_val'] is not None])
        
        print(f"   Average final train loss: {avg_final_train:.6f}")
        if not np.isnan(avg_final_val):
            print(f"   Average final val loss:   {avg_final_val:.6f}")
        
        # Check if later stages improved
        if len(results) > 1:
            stage0_loss = results[0]['final_train']
            later_stages = [r['final_train'] for s, r in results.items() if s > 0]
            if later_stages:
                avg_later = np.mean(later_stages)
                improvement = (1 - avg_later/stage0_loss) * 100
                print(f"   Stage 0 → Later stages improvement: {improvement:.2f}%")
                if improvement < 10:
                    print(f"   ⚠️  Warning: Later stages show minimal improvement!")
    
    return results, all_train_losses, all_val_losses

def analyze_baseline():
    """Analyze baseline Diffusion Policy results"""
    print("\n" + "="*70)
    print("BASELINE DIFFUSION POLICY RESULTS")
    print("="*70)
    
    log_file = baseline_dir / "logs.json.txt"
    if not log_file.exists():
        print(f"❌ Error: {log_file} not found!")
        return None, None, None
    
    data = load_logs(log_file)
    if len(data) == 0:
        print(f"❌ Error: {log_file} is empty!")
        return None, None, None
    
    # Extract metrics - baseline might not have train_loss_avg/val_loss_avg
    # Check what keys are available
    sample_keys = set(data[0].keys())
    print(f"   Available keys: {sample_keys}")
    
    # Try to extract losses
    train_losses = []
    val_losses = []
    
    for d in data:
        if 'train_loss' in d:
            train_losses.append(d['train_loss'])
        if 'val_loss' in d:
            val_losses.append(d['val_loss'])
    
    if len(train_losses) == 0:
        print(f"❌ Error: No training loss data found!")
        return None, None, None
    
    initial_loss = train_losses[0]
    final_loss = train_losses[-1]
    min_train_loss = min(train_losses)
    
    final_val_loss = val_losses[-1] if len(val_losses) > 0 else None
    min_val_loss = min(val_losses) if len(val_losses) > 0 else None
    
    results = {
        'initial_train': initial_loss,
        'final_train': final_loss,
        'final_val': final_val_loss,
        'min_train': min_train_loss,
        'min_val': min_val_loss,
        'epochs': len([d for d in data if 'epoch' in d]),
        'data_points': len(data)
    }
    
    print(f"\n📊 Baseline Diffusion Policy:")
    print(f"   Data points: {len(data)}")
    print(f"   Initial train loss: {initial_loss:.6f}")
    print(f"   Final train loss:   {final_loss:.6f}")
    print(f"   Min train loss:     {min_train_loss:.6f}")
    if final_val_loss is not None:
        print(f"   Final val loss:     {final_val_loss:.6f}")
        if min_val_loss is not None:
            print(f"   Min val loss:       {min_val_loss:.6f}")
        # Check for overfitting
        train_val_gap = final_loss - final_val_loss
        if abs(train_val_gap) > 0.01:
            if train_val_gap > 0:
                print(f"   ⚠️  Overfitting detected! Train loss > Val loss by {train_val_gap:.6f}")
            else:
                print(f"   ✅ Good generalization! Val loss < Train loss by {abs(train_val_gap):.6f}")
    print(f"   Improvement:        {(1 - final_loss/initial_loss)*100:.2f}%")
    
    # Check convergence
    if len(train_losses) > 50:
        recent_losses = train_losses[-50:]
        loss_std = np.std(recent_losses)
        loss_mean = np.mean(recent_losses)
        cv = loss_std / loss_mean if loss_mean > 0 else 0
        print(f"   Recent loss std:    {loss_std:.6f} (CV: {cv:.4f})")
        if cv < 0.1:
            print(f"   ✅ Model appears converged (low variance)")
        elif cv > 0.3:
            print(f"   ⚠️  High variance - model may not be converged")
    
    return results, train_losses, val_losses

def check_issues(method1_results, baseline_results):
    """Check for common issues"""
    print("\n" + "="*70)
    print("ISSUE ANALYSIS")
    print("="*70)
    
    issues = []
    
    # Method 1 issues
    if method1_results:
        for stage_idx, r in method1_results.items():
            # Check if loss increased
            if r['final_train'] > r['initial_train']:
                issues.append(f"⚠️  Method 1 Stage {stage_idx}: Loss increased during training!")
            
            # Check for overfitting
            if r['final_val'] is not None:
                gap = r['final_train'] - r['final_val']
                if gap > 0.01:
                    issues.append(f"⚠️  Method 1 Stage {stage_idx}: Overfitting (train-val gap: {gap:.6f})")
            
            # Check if loss is too high
            if r['final_train'] > 0.1:
                issues.append(f"⚠️  Method 1 Stage {stage_idx}: Final loss seems high ({r['final_train']:.6f})")
    
    # Baseline issues
    if baseline_results:
        r = baseline_results
        # Check if loss increased
        if r['final_train'] > r['initial_train']:
            issues.append(f"⚠️  Baseline: Loss increased during training!")
        
        # Check for overfitting
        if r['final_val'] is not None:
            gap = r['final_train'] - r['final_val']
            if gap > 0.01:
                issues.append(f"⚠️  Baseline: Overfitting (train-val gap: {gap:.6f})")
        
        # Check if loss is too high
        if r['final_train'] > 0.1:
            issues.append(f"⚠️  Baseline: Final loss seems high ({r['final_train']:.6f})")
        
        # Check convergence
        if r['final_train'] / r['min_train'] > 1.5:
            issues.append(f"⚠️  Baseline: Model may have diverged (final/min ratio: {r['final_train']/r['min_train']:.2f})")
    
    # Comparison issues
    if method1_results and baseline_results:
        method1_best = min([r['final_train'] for r in method1_results.values()])
        baseline_final = baseline_results['final_train']
        
        if method1_best > baseline_final * 1.5:
            issues.append(f"⚠️  Method 1 performs worse than baseline ({method1_best:.6f} vs {baseline_final:.6f})")
        elif method1_best < baseline_final * 0.5:
            issues.append(f"✅ Method 1 performs significantly better than baseline!")
    
    if len(issues) == 0:
        print("✅ No major issues detected!")
    else:
        for issue in issues:
            print(issue)
    
    return issues

def plot_comparison(method1_results, baseline_results, method1_train_losses, baseline_train_losses):
    """Create comparison plots"""
    print("\n" + "="*70)
    print("GENERATING COMPARISON PLOTS")
    print("="*70)
    
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    
    # Plot 1: Training loss curves
    ax1 = fig.add_subplot(gs[0, 0])
    if method1_train_losses:
        for stage_idx, losses in method1_train_losses.items():
            epochs = np.arange(len(losses))
            ax1.plot(epochs, losses, label=f'Method 1 Stage {stage_idx}', alpha=0.7, linewidth=2)
    if baseline_train_losses:
        epochs = np.arange(len(baseline_train_losses))
        ax1.plot(epochs, baseline_train_losses, label='Baseline DP', 
                color='red', linestyle='--', linewidth=2, alpha=0.8)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Training Loss')
    ax1.set_title('Training Loss Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_yscale('log')
    
    # Plot 2: Final losses comparison
    ax2 = fig.add_subplot(gs[0, 1])
    if method1_results and baseline_results:
        stages = list(method1_results.keys())
        method1_finals = [method1_results[s]['final_train'] for s in stages]
        baseline_final = baseline_results['final_train']
        
        x = np.arange(len(stages) + 1)
        width = 0.6
        bars = ax2.bar(x[:-1], method1_finals, width, label='Method 1', alpha=0.8, color='blue')
        bars_baseline = ax2.bar(x[-1], baseline_final, width, label='Baseline', alpha=0.8, color='red')
        
        ax2.set_xticks(x)
        ax2.set_xticklabels([f'Stage {s}' for s in stages] + ['Baseline'])
        ax2.set_ylabel('Final Training Loss')
        ax2.set_title('Final Loss Comparison')
        ax2.legend()
        ax2.set_yscale('log')
        ax2.grid(True, alpha=0.3, axis='y')
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=9)
        height = bars_baseline[0].get_height()
        ax2.text(bars_baseline[0].get_x() + bars_baseline[0].get_width()/2., height,
                f'{height:.4f}', ha='center', va='bottom', fontsize=9)
    
    # Plot 3: Validation loss comparison (if available)
    ax3 = fig.add_subplot(gs[1, 0])
    if method1_results and baseline_results:
        stages = list(method1_results.keys())
        method1_vals = [method1_results[s]['final_val'] for s in stages if method1_results[s]['final_val'] is not None]
        baseline_val = baseline_results['final_val']
        
        if len(method1_vals) > 0 and baseline_val is not None:
            x = np.arange(len(method1_vals) + 1)
            width = 0.6
            bars = ax3.bar(x[:-1], method1_vals, width, label='Method 1', alpha=0.8, color='green')
            bars_baseline = ax3.bar(x[-1], baseline_val, width, label='Baseline', alpha=0.8, color='orange')
            
            ax3.set_xticks(x)
            ax3.set_xticklabels([f'Stage {s}' for s in stages[:len(method1_vals)]] + ['Baseline'])
            ax3.set_ylabel('Final Validation Loss')
            ax3.set_title('Validation Loss Comparison')
            ax3.legend()
            ax3.set_yscale('log')
            ax3.grid(True, alpha=0.3, axis='y')
        else:
            ax3.text(0.5, 0.5, 'Validation loss data\nnot available', 
                    ha='center', va='center', transform=ax3.transAxes, fontsize=14)
            ax3.set_title('Validation Loss Comparison')
    
    # Plot 4: Summary statistics
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.axis('off')
    
    summary_text = "SUMMARY STATISTICS\n" + "="*40 + "\n\n"
    
    if method1_results:
        summary_text += "METHOD 1:\n"
        for stage_idx, r in method1_results.items():
            summary_text += f"  Stage {stage_idx}:\n"
            summary_text += f"    Final Train: {r['final_train']:.6f}\n"
            if r['final_val'] is not None:
                summary_text += f"    Final Val:   {r['final_val']:.6f}\n"
            summary_text += "\n"
    
    if baseline_results:
        summary_text += "BASELINE:\n"
        summary_text += f"  Final Train: {baseline_results['final_train']:.6f}\n"
        if baseline_results['final_val'] is not None:
            summary_text += f"  Final Val:   {baseline_results['final_val']:.6f}\n"
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, 
            fontsize=10, verticalalignment='top', fontfamily='monospace')
    
    plt.suptitle('Model Results Comparison', fontsize=16, fontweight='bold', y=0.98)
    
    # Save plot
    output_path = method1_dir.parent / "model_comparison_analysis.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Comparison plot saved to: {output_path}")
    
    plt.close()

def main():
    print("🔍 Analyzing Model Results...")
    print()
    
    # Analyze Method 1
    method1_results, method1_train_losses, method1_val_losses = analyze_method1()
    
    # Analyze Baseline
    baseline_results, baseline_train_losses, baseline_val_losses = analyze_baseline()
    
    # Check for issues
    issues = check_issues(method1_results, baseline_results)
    
    # Generate plots
    if method1_results and baseline_results:
        plot_comparison(method1_results, baseline_results, method1_train_losses, baseline_train_losses)
    
    # Final summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)
    
    if method1_results:
        print("\n✅ Method 1 model analysis complete")
        print(f"   - {len(method1_results)} stages analyzed")
    
    if baseline_results:
        print("\n✅ Baseline model analysis complete")
        print(f"   - {baseline_results['data_points']} data points analyzed")
    
    if len(issues) == 0:
        print("\n✅ No critical issues found!")
    else:
        print(f"\n⚠️  Found {len(issues)} potential issues (see above)")
    
    print("\n" + "="*70)
    print("NEXT STEPS:")
    print("="*70)
    print("1. Review the issues above")
    print("2. Check the comparison plot: model_comparison_analysis.png")
    print("3. Run environment evaluation to compare task performance:")
    print("   - Method 1: python eval_method1.py -c <checkpoint> -o <output_dir>")
    print("   - Baseline: python eval.py -c <checkpoint> -o <output_dir>")
    print("4. Compare success rates and trajectory quality")

if __name__ == "__main__":
    main()

