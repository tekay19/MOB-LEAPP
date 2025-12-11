"""
Model Evaluation and Visualization
Detaylı performans analizi ve görselleştirmeler
"""

import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.metrics import (
    classification_report, confusion_matrix, 
    accuracy_score, f1_score, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
import warnings

warnings.filterwarnings('ignore')

# Plotting settings
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300


class ModelEvaluator:
    """Model performansını değerlendirme ve görselleştirme sınıfı"""
    
    def __init__(self, model_dir='/Users/semihtekay/MLOPS/models'):
        self.model_dir = Path(model_dir)
        self.best_model = None
        self.feature_engineer = None
        self.scaler = None
        
    def load_pipeline(self):
        """Kaydedilmiş modelleri yükle"""
        print("📦 Modeller yükleniyor...")
        
        with open(self.model_dir / 'best_model.pkl', 'rb') as f:
            self.best_model = pickle.load(f)
        print("   ✅ best_model.pkl")
        
        with open(self.model_dir / 'feature_engineer.pkl', 'rb') as f:
            self.feature_engineer = pickle.load(f)
        print("   ✅ feature_engineer.pkl")
        
        with open(self.model_dir / 'scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        print("   ✅ scaler.pkl")
        
        print("✅ Tüm modeller yüklendi!\n")
    
    def prepare_test_data(self, data_path=None):
        """Test verisini hazırla"""
        if data_path is None:
            data_path = Path.home() / ".cache/kagglehub/datasets/brsdincer/star-type-classification/versions/1/Stars.csv"
        
        from sklearn.model_selection import train_test_split
        
        df = pd.read_csv(data_path)
        df_engineered = self.feature_engineer.fit_transform(df, target_col='Type')
        
        # Kategorik kolonları çıkar
        df_engineered = df_engineered.drop(columns=['Color', 'Spectral_Class'], errors='ignore')
        
        X = df_engineered.drop(columns=['Type'])
        y = df_engineered['Type']
        
        # Same split as training
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_test, X_test_scaled, y_test
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path='/Users/semihtekay/MLOPS/confusion_matrix.png'):
        """Confusion matrix görselleştir"""
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True, 
                    square=True, linewidths=1, linecolor='gray')
        
        plt.title('Confusion Matrix - Star Type Classification', fontsize=18, fontweight='bold', pad=20)
        plt.xlabel('Predicted Star Type', fontsize=14, fontweight='bold')
        plt.ylabel('True Star Type', fontsize=14, fontweight='bold')
        
        # Sınıf isimlerini ekle (0-5)
        star_types = ['Type 0\n(Brown Dwarf)', 'Type 1\n(Red Dwarf)', 'Type 2\n(White Dwarf)',
                      'Type 3\n(Main Seq.)', 'Type 4\n(Supergiant)', 'Type 5\n(Hypergiant)']
        
        plt.xticks(np.arange(len(star_types)) + 0.5, star_types, rotation=45, ha='right')
        plt.yticks(np.arange(len(star_types)) + 0.5, star_types, rotation=0)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Confusion matrix kaydedildi: {save_path}")
        plt.close()
    
    def plot_classification_report(self, y_true, y_pred, save_path='/Users/semihtekay/MLOPS/classification_report.png'):
        """Classification report görselleştir"""
        from sklearn.metrics import precision_recall_fscore_support
        
        precision, recall, f1, support = precision_recall_fscore_support(y_true, y_pred)
        
        # DataFrame oluştur
        metrics_df = pd.DataFrame({
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'Support': support
        }, index=[f'Type {i}' for i in range(len(precision))])
        
        # Plot
        fig, ax = plt.subplots(1, 2, figsize=(16, 6))
        
        # Bar plot
        metrics_df[['Precision', 'Recall', 'F1-Score']].plot(kind='bar', ax=ax[0], 
                                                               color=['#3498db', '#2ecc71', '#e74c3c'])
        ax[0].set_title('Classification Metrics by Star Type', fontsize=16, fontweight='bold')
        ax[0].set_xlabel('Star Type', fontsize=12, fontweight='bold')
        ax[0].set_ylabel('Score', fontsize=12, fontweight='bold')
        ax[0].set_ylim([0, 1.1])
        ax[0].legend(['Precision', 'Recall', 'F1-Score'], loc='lower right')
        ax[0].grid(axis='y', alpha=0.3)
        ax[0].set_xticklabels(ax[0].get_xticklabels(), rotation=45)
        
        # Support plot
        metrics_df[['Support']].plot(kind='bar', ax=ax[1], color='#9b59b6')
        ax[1].set_title('Sample Distribution by Star Type', fontsize=16, fontweight='bold')
        ax[1].set_xlabel('Star Type', fontsize=12, fontweight='bold')
        ax[1].set_ylabel('Number of Samples', fontsize=12, fontweight='bold')
        ax[1].legend(['Support'], loc='upper right')
        ax[1].grid(axis='y', alpha=0.3)
        ax[1].set_xticklabels(ax[1].get_xticklabels(), rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Classification report kaydedildi: {save_path}")
        plt.close()
        
        # Print text report
        print("\n📊 CLASSIFICATION REPORT:")
        print("=" * 80)
        print(classification_report(y_true, y_pred, 
                                   target_names=[f'Type {i}' for i in range(6)]))
    
    def plot_roc_curves(self, X_test, y_test, save_path='/Users/semihtekay/MLOPS/roc_curves.png'):
        """ROC curves (multi-class)"""
        # Binarize labels
        y_bin = label_binarize(y_test, classes=[0, 1, 2, 3, 4, 5])
        n_classes = y_bin.shape[1]
        
        # Predict probabilities
        try:
            y_score = self.best_model.predict_proba(X_test)
        except AttributeError:
            print("⚠️  Model predict_proba desteklemiyor, ROC curve atlaniyor")
            return
        
        # Compute ROC curve for each class
        fpr = dict()
        tpr = dict()
        roc_auc = dict()
        
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_score[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        
        # Plot
        plt.figure(figsize=(12, 10))
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
        
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                    label=f'Type {i} (AUC = {roc_auc[i]:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=14, fontweight='bold')
        plt.ylabel('True Positive Rate', fontsize=14, fontweight='bold')
        plt.title('ROC Curves - Multi-Class Star Classification', fontsize=16, fontweight='bold', pad=20)
        plt.legend(loc="lower right", fontsize=11)
        plt.grid(alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ ROC curves kaydedildi: {save_path}")
        plt.close()
    
    def plot_feature_importance(self, save_path='/Users/semihtekay/MLOPS/feature_importance.png'):
        """Feature importance görselleştir (Random Forest'ten)"""
        # Random Forest modelini yükle
        with open(self.model_dir / 'random_forest.pkl', 'rb') as f:
            rf_model = pickle.load(f)
        
        # Feature names
        data_path = Path.home() / ".cache/kagglehub/datasets/brsdincer/star-type-classification/versions/1/Stars.csv"
        df = pd.read_csv(data_path)
        df_engineered = self.feature_engineer.fit_transform(df, target_col='Type')
        df_engineered = df_engineered.drop(columns=['Color', 'Spectral_Class', 'Type'], errors='ignore')
        feature_names = df_engineered.columns.tolist()
        
        # Get feature importance
        importance = rf_model.feature_importances_
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': importance
        }).sort_values('Importance', ascending=False).head(15)
        
        # Plot
        plt.figure(figsize=(12, 10))
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(importance_df)))
        
        plt.barh(importance_df['Feature'], importance_df['Importance'], color=colors, edgecolor='black')
        plt.xlabel('Importance Score', fontsize=14, fontweight='bold')
        plt.ylabel('Features', fontsize=14, fontweight='bold')
        plt.title('Top 15 Most Important Features (Random Forest)', fontsize=16, fontweight='bold', pad=20)
        plt.gca().invert_yaxis()
        plt.grid(axis='x', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Feature importance kaydedildi: {save_path}")
        plt.close()


def main():
    """Ana değerlendirme fonksiyonu"""
    print("=" * 80)
    print("🔍 MODEL DEĞERLENDİRME VE GÖRSELLEŞTİRME")
    print("=" * 80)
    print()
    
    # Evaluator oluştur
    evaluator = ModelEvaluator()
    
    # Modelleri yükle
    evaluator.load_pipeline()
    
    # Test verisini hazırla
    print("📊 Test verisi hazırlanıyor...")
    X_test, X_test_scaled, y_test = evaluator.prepare_test_data()
    print(f"   ✅ {len(y_test)} test örneği hazırlandı\n")
    
    # Tahmin
    print("🔮 Tahminler yapılıyor...")
    y_pred = evaluator.best_model.predict(X_test_scaled)
    print("   ✅ Tahminler tamamlandı\n")
    
    # Metriks
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    
    print("📈 GENEL PERFORMANS METRİKLERİ")
    print("=" * 80)
    print(f"   🎯 Test Accuracy:     {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"   🎯 Weighted F1-Score: {f1:.4f}")
    print()
    
    # Görselleştirmeler
    print("🎨 Görselleştirmeler oluşturuluyor...")
    print("=" * 80)
    
    evaluator.plot_confusion_matrix(y_test, y_pred)
    evaluator.plot_classification_report(y_test, y_pred)
    evaluator.plot_roc_curves(X_test_scaled, y_test)
    evaluator.plot_feature_importance()
    
    print("\n" + "=" * 80)
    print("✨ DEĞERLENDİRME TAMAMLANDI!")
    print("=" * 80)


if __name__ == "__main__":
    main()
