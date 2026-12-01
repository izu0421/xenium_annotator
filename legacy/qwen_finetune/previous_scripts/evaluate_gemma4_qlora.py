"""
Evaluation script for comparing finetuned vs zero-shot Gemma4 performance.
Computes various metrics including accuracy, precision, recall, F1, and hallucination rates.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class Gemma4Evaluator:
    """Evaluation utilities for Gemma4 models"""
    
    def __init__(self, ground_truth_path: Optional[str] = None):
        """
        Initialize evaluator.
        
        Args:
            ground_truth_path: Path to CSV with ground truth labels
                               Should have columns: cell_id, marker, ground_truth_call
        """
        self.ground_truth = None
        if ground_truth_path and Path(ground_truth_path).exists():
            self.ground_truth = pd.read_csv(ground_truth_path)
            logger.info(f"Loaded ground truth from: {ground_truth_path}")
    
    def compute_metrics(
        self,
        predictions: pd.DataFrame,
        ground_truth: Optional[pd.DataFrame] = None,
    ) -> Dict[str, float]:
        """
        Compute classification metrics.
        
        Args:
            predictions: DataFrame with columns ['signal_call', 'confidence']
            ground_truth: DataFrame with column ['ground_truth_call']
                         If None, uses self.ground_truth
        
        Returns:
            Dictionary of metrics
        """
        
        if ground_truth is None:
            ground_truth = self.ground_truth
        
        if ground_truth is None or len(ground_truth) == 0:
            logger.warning("No ground truth provided")
            return {}
        
        # Merge predictions with ground truth
        merged = predictions.copy()
        merged['ground_truth'] = ground_truth['ground_truth_call'].values
        
        # Convert to binary (SIGNAL=1, NOISE=0)
        y_true = (merged['ground_truth'] == 'SIGNAL').astype(int)
        y_pred = (merged['signal_call'] == 'SIGNAL').astype(int)
        y_conf = merged['confidence'].values
        
        # Compute metrics
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_conf) if len(np.unique(y_true)) > 1 else np.nan,
        }
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred)
        metrics['tn'] = cm[0, 0]
        metrics['fp'] = cm[0, 1]
        metrics['fn'] = cm[1, 0]
        metrics['tp'] = cm[1, 1]
        metrics['specificity'] = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
        metrics['sensitivity'] = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0
        
        return metrics
    
    def compute_marker_metrics(
        self,
        predictions: pd.DataFrame,
        ground_truth: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Compute metrics per marker/protein.
        
        Args:
            predictions: DataFrame with columns ['marker', 'signal_call', 'confidence']
            ground_truth: DataFrame with columns ['marker', 'ground_truth_call']
        
        Returns:
            DataFrame with per-marker metrics
        """
        
        if ground_truth is None:
            ground_truth = self.ground_truth
        
        if ground_truth is None or len(ground_truth) == 0:
            logger.warning("No ground truth provided")
            return pd.DataFrame()
        
        # Merge
        merged = predictions.copy()
        merged['ground_truth'] = ground_truth['ground_truth_call'].values
        
        marker_metrics = []
        
        for marker in merged['marker'].unique():
            marker_data = merged[merged['marker'] == marker]
            
            if len(marker_data) < 2:
                continue
            
            y_true = (marker_data['ground_truth'] == 'SIGNAL').astype(int)
            y_pred = (marker_data['signal_call'] == 'SIGNAL').astype(int)
            y_conf = marker_data['confidence'].values
            
            metrics = {
                'marker': marker,
                'n_samples': len(marker_data),
                'n_signal': (y_pred == 1).sum(),
                'n_noise': (y_pred == 0).sum(),
                'accuracy': accuracy_score(y_true, y_pred),
                'precision': precision_score(y_true, y_pred, zero_division=0),
                'recall': recall_score(y_true, y_pred, zero_division=0),
                'f1': f1_score(y_true, y_pred, zero_division=0),
                'mean_confidence': y_conf.mean(),
                'std_confidence': y_conf.std(),
            }
            
            try:
                metrics['roc_auc'] = roc_auc_score(y_true, y_conf)
            except:
                metrics['roc_auc'] = np.nan
            
            marker_metrics.append(metrics)
        
        return pd.DataFrame(marker_metrics)
    
    def compute_hallucination_rate(
        self,
        grounded_predictions: pd.DataFrame,
        blind_predictions: pd.DataFrame,
    ) -> Dict[str, float]:
        """
        Compute hallucination rate between grounded and blind predictions.
        
        Hallucination: Model makes confident prediction without image that contradicts image+text prediction.
        
        Args:
            grounded_predictions: Model output with image (columns: signal_call, confidence)
            blind_predictions: Model output without image (columns: signal_call, confidence)
        
        Returns:
            Dictionary with hallucination metrics
        """
        
        merged = pd.DataFrame({
            'grounded_call': grounded_predictions['signal_call'],
            'blind_call': blind_predictions['signal_call'],
            'grounded_conf': grounded_predictions['confidence'],
            'blind_conf': blind_predictions['confidence'],
        })
        
        # Disagreement: calls differ
        disagree = (merged['grounded_call'] != merged['blind_call']).sum()
        
        # High-confidence disagreement: both >0.7 confidence but different calls
        hc_disagree = (
            (merged['grounded_call'] != merged['blind_call']) &
            (merged['grounded_conf'] > 0.7) &
            (merged['blind_conf'] > 0.7)
        ).sum()
        
        # Blind-confident hallucination: blind is wrong but very confident
        blind_confident = (
            (merged['grounded_call'] != merged['blind_call']) &
            (merged['blind_conf'] > 0.8)
        ).sum()
        
        total = len(merged)
        
        metrics = {
            'total_pairs': total,
            'disagreement_rate': disagree / total if total > 0 else 0,
            'high_conf_disagreement_rate': hc_disagree / total if total > 0 else 0,
            'blind_confident_hallucination_rate': blind_confident / total if total > 0 else 0,
        }
        
        return metrics
    
    def plot_confusion_matrix(
        self,
        predictions: pd.DataFrame,
        ground_truth: Optional[pd.DataFrame] = None,
        output_path: Optional[str] = None,
    ):
        """Plot confusion matrix"""
        
        if ground_truth is None:
            ground_truth = self.ground_truth
        
        if ground_truth is None:
            logger.warning("No ground truth for plotting")
            return
        
        merged = predictions.copy()
        merged['ground_truth'] = ground_truth['ground_truth_call'].values
        
        y_true = (merged['ground_truth'] == 'SIGNAL').astype(int)
        y_pred = (merged['signal_call'] == 'SIGNAL').astype(int)
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=['NOISE', 'SIGNAL'],
            yticklabels=['NOISE', 'SIGNAL'],
        )
        plt.xlabel('Predicted')
        plt.ylabel('Ground Truth')
        plt.title('Confusion Matrix')
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to: {output_path}")
        
        plt.close()
    
    def plot_roc_curve(
        self,
        predictions: pd.DataFrame,
        ground_truth: Optional[pd.DataFrame] = None,
        output_path: Optional[str] = None,
    ):
        """Plot ROC curve"""
        
        if ground_truth is None:
            ground_truth = self.ground_truth
        
        if ground_truth is None:
            logger.warning("No ground truth for plotting")
            return
        
        merged = predictions.copy()
        merged['ground_truth'] = ground_truth['ground_truth_call'].values
        
        y_true = (merged['ground_truth'] == 'SIGNAL').astype(int)
        y_conf = merged['confidence'].values
        
        fpr, tpr, thresholds = roc_curve(y_true, y_conf)
        auc = roc_auc_score(y_true, y_conf)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, label=f'ROC curve (AUC = {auc:.3f})', linewidth=2)
        plt.plot([0, 1], [0, 1], 'k--', label='Random classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve')
        plt.legend()
        plt.grid(alpha=0.3)
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"ROC curve saved to: {output_path}")
        
        plt.close()
    
    def plot_confidence_distribution(
        self,
        predictions: pd.DataFrame,
        output_path: Optional[str] = None,
    ):
        """Plot confidence distribution for SIGNAL vs NOISE"""
        
        signal_conf = predictions[predictions['signal_call'] == 'SIGNAL']['confidence']
        noise_conf = predictions[predictions['signal_call'] == 'NOISE']['confidence']
        
        plt.figure(figsize=(10, 6))
        
        plt.hist(signal_conf, bins=30, alpha=0.6, label=f'SIGNAL (n={len(signal_conf)})', color='green')
        plt.hist(noise_conf, bins=30, alpha=0.6, label=f'NOISE (n={len(noise_conf)})', color='red')
        
        plt.xlabel('Confidence')
        plt.ylabel('Frequency')
        plt.title('Confidence Distribution by Prediction Class')
        plt.legend()
        plt.grid(alpha=0.3)
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Confidence distribution plot saved to: {output_path}")
        
        plt.close()
    
    def plot_marker_performance(
        self,
        marker_metrics: pd.DataFrame,
        output_path: Optional[str] = None,
    ):
        """Plot per-marker F1 and accuracy"""
        
        if len(marker_metrics) == 0:
            logger.warning("No marker metrics to plot")
            return
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # F1 scores
        axes[0].barh(marker_metrics['marker'], marker_metrics['f1'], color='steelblue')
        axes[0].set_xlabel('F1 Score')
        axes[0].set_title('F1 Score by Marker')
        axes[0].set_xlim([0, 1])
        axes[0].grid(alpha=0.3, axis='x')
        
        # Accuracy
        axes[1].barh(marker_metrics['marker'], marker_metrics['accuracy'], color='coral')
        axes[1].set_xlabel('Accuracy')
        axes[1].set_title('Accuracy by Marker')
        axes[1].set_xlim([0, 1])
        axes[1].grid(alpha=0.3, axis='x')
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=150, bbox_inches='tight')
            logger.info(f"Marker performance plot saved to: {output_path}")
        
        plt.close()


def main():
    """Example evaluation workflow"""
    
    # Load predictions
    predictions = pd.read_csv("gemma4_inference_results.csv")
    
    # Mock ground truth (in practice, this would come from manual annotations)
    ground_truth = pd.read_csv("ground_truth.csv")  # columns: cell_id, marker, ground_truth_call
    
    # Initialize evaluator
    evaluator = Gemma4Evaluator()
    
    logger.info("="*80)
    logger.info("Overall Metrics")
    logger.info("="*80)
    
    metrics = evaluator.compute_metrics(predictions, ground_truth)
    for key, value in metrics.items():
        logger.info(f"{key}: {value:.4f}")
    
    logger.info("\n" + "="*80)
    logger.info("Per-Marker Metrics")
    logger.info("="*80)
    
    marker_metrics = evaluator.compute_marker_metrics(predictions, ground_truth)
    print(marker_metrics.to_string())
    marker_metrics.to_csv("eval_marker_metrics.csv", index=False)
    
    logger.info("\n" + "="*80)
    logger.info("Generating Plots")
    logger.info("="*80)
    
    evaluator.plot_confusion_matrix(predictions, ground_truth, "eval_confusion_matrix.png")
    evaluator.plot_roc_curve(predictions, ground_truth, "eval_roc_curve.png")
    evaluator.plot_confidence_distribution(predictions, "eval_confidence_dist.png")
    evaluator.plot_marker_performance(marker_metrics, "eval_marker_performance.png")
    
    logger.info("Evaluation complete!")


if __name__ == "__main__":
    main()
