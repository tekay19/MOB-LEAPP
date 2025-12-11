"""
Advanced ML Training Pipeline for Star Classification
Ensemble learning ile yüksek performanslı model
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import pickle
from datetime import datetime

# ML Libraries
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, 
                             accuracy_score, f1_score, precision_score, recall_score)

# Models
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

# Imbalanced data handling
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# Feature engineering
from feature_engineering import StarFeatureEngineer

warnings.filterwarnings('ignore')

# Plot settings
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (14, 10)


class StarClassificationPipeline:
    """Gelişmiş yıldız sınıflandırma pipeline'ı"""
    
    def __init__(self, random_state=42):
        self.random_state = random_state
        self.feature_engineer = StarFeatureEngineer()
        self.scaler = StandardScaler()
        self.models = {}
        self.best_model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_names = None
        
    def load_data(self, data_path=None):
        """Veriyi yükle"""
        if data_path is None:
            data_path = Path.home() / ".cache/kagglehub/datasets/brsdincer/star-type-classification/versions/1/Stars.csv"
        
        print("📥 Veri yükleniyor...")
        df = pd.read_csv(data_path)
        print(f"   ✅ {len(df)} yıldız yüklendi")
        return df
    
    def prepare_data(self, df, test_size=0.2):
        """Veriyi hazırla: Feature engineering, split, scale"""
        print("\n🔧 VERİ HAZIRLAMA")
        print("=" * 80)
        
        # Feature engineering
        df_engineered = self.feature_engineer.fit_transform(df, target_col='Type')
        
        # Orijinal kategorik kolonları çıkar (encoded versiyonları var)
        cols_to_drop = ['Color', 'Spectral_Class']
        df_engineered = df_engineered.drop(columns=cols_to_drop, errors='ignore')
        
        # X ve y ayrımı
        X = df_engineered.drop(columns=['Type'])
        y = df_engineered['Type']
        
        self.feature_names = X.columns.tolist()
        print(f"   📊 Toplam özellik sayısı: {len(self.feature_names)}")
        
        # Train-test split (stratified)
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y
        )
        
        print(f"   📈 Train boyutu: {len(self.X_train)} ({len(self.X_train)/len(X)*100:.1f}%)")
        print(f"   📉 Test boyutu: {len(self.X_test)} ({len(self.X_test)/len(X)*100:.1f}%)")
        
        print("\n   🎯 Sınıf dağılımları:")
        print(f"      Train: {dict(self.y_train.value_counts().sort_index())}")
        print(f"      Test:  {dict(self.y_test.value_counts().sort_index())}")
        
        # Scaling
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print("   ✅ Veri hazırlama tamamlandı!")
        
        return self.X_train_scaled, self.X_test_scaled, self.y_train, self.y_test
    
    def apply_smote(self):
        """SMOTE ile sınıf dengeleme"""
        print("\n⚖️  SMOTE ile sınıf dengeleme...")
        
        smote = SMOTE(random_state=self.random_state, k_neighbors=3)
        self.X_train_resampled, self.y_train_resampled = smote.fit_resample(
            self.X_train_scaled, self.y_train
        )
        
        print(f"   Öncesi: {len(self.y_train)} örnek")
        print(f"   Sonrası: {len(self.y_train_resampled)} örnek")
        print(f"   Yeni dağılım: {dict(pd.Series(self.y_train_resampled).value_counts().sort_index())}")
        print("   ✅ SMOTE uygulandı!")
        
        return self.X_train_resampled, self.y_train_resampled
    
    def build_models(self):
        """Farklı ML modellerini oluştur"""
        print("\n🤖 MODELLER OLUŞTURULUYOR")
        print("=" * 80)
        
        # 1. Random Forest
        self.models['Random Forest'] = RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state,
            n_jobs=-1,
            class_weight='balanced'
        )
        print("   ✅ Random Forest hazır")
        
        # 2. XGBoost
        self.models['XGBoost'] = XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            n_jobs=-1,
            eval_metric='mlogloss'
        )
        print("   ✅ XGBoost hazır")
        
        # 3. LightGBM
        self.models['LightGBM'] = LGBMClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            num_leaves=31,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1
        )
        print("   ✅ LightGBM hazır")
        
        # 4. CatBoost
        self.models['CatBoost'] = CatBoostClassifier(
            iterations=200,
            depth=8,
            learning_rate=0.1,
            random_state=self.random_state,
            verbose=0
        )
        print("   ✅ CatBoost hazır")
        
        # 5. Neural Network
        self.models['Neural Network'] = MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            solver='adam',
            max_iter=500,
            random_state=self.random_state,
            early_stopping=True,
            validation_fraction=0.1
        )
        print("   ✅ Neural Network hazır")
        
        print(f"\n   🎯 Toplam {len(self.models)} model oluşturuldu!")
        
    def train_individual_models(self, X_train, y_train):
        """Her modeli ayrı ayrı eğit ve değerlendir"""
        print("\n🏋️  MODELLER EĞİTİLİYOR")
        print("=" * 80)
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\n   🔄 {name} eğitiliyor...")
            
            # Eğitim
            model.fit(X_train, y_train)
            
            # Train ve test tahminleri
            train_pred = model.predict(self.X_train_scaled)
            test_pred = model.predict(self.X_test_scaled)
            
            # Metrikler
            train_acc = accuracy_score(self.y_train, train_pred)
            test_acc = accuracy_score(self.y_test, test_pred)
            test_f1 = f1_score(self.y_test, test_pred, average='weighted')
            
            # Cross-validation
            cv_scores = cross_val_score(
                model, X_train, y_train, 
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state),
                scoring='accuracy',
                n_jobs=-1
            )
            
            results[name] = {
                'model': model,
                'train_accuracy': train_acc,
                'test_accuracy': test_acc,
                'test_f1': test_f1,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std()
            }
            
            print(f"      Train Acc: {train_acc:.4f}")
            print(f"      Test Acc:  {test_acc:.4f}")
            print(f"      Test F1:   {test_f1:.4f}")
            print(f"      CV Score:  {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
        
        return results
    
    def build_ensemble(self, X_train, y_train):
        """Stacking ensemble modeli oluştur"""
        print("\n🏆 ENSEMBLE MODEL OLUŞTURULUYOR")
        print("=" * 80)
        
        # Base estimators
        estimators = [
            ('rf', self.models['Random Forest']),
            ('xgb', self.models['XGBoost']),
            ('lgb', self.models['LightGBM']),
            ('cb', self.models['CatBoost'])
        ]
        
        # Meta-learner
        meta_learner = LogisticRegression(
            multi_class='multinomial',
            max_iter=1000,
            random_state=self.random_state
        )
        
        # Stacking classifier
        stacking_clf = StackingClassifier(
            estimators=estimators,
            final_estimator=meta_learner,
            cv=5,
            n_jobs=-1
        )
        
        print("   🔄 Stacking ensemble eğitiliyor...")
        stacking_clf.fit(X_train, y_train)
        
        # Değerlendirme
        train_pred = stacking_clf.predict(self.X_train_scaled)
        test_pred = stacking_clf.predict(self.X_test_scaled)
        
        train_acc = accuracy_score(self.y_train, train_pred)
        test_acc = accuracy_score(self.y_test, test_pred)
        test_f1 = f1_score(self.y_test, test_pred, average='weighted')
        
        print(f"\n   📊 ENSEMBLE PERFORMANSI:")
        print(f"      Train Accuracy: {train_acc:.4f}")
        print(f"      Test Accuracy:  {test_acc:.4f}")
        print(f"      Test F1-Score:  {test_f1:.4f}")
        
        self.best_model = stacking_clf
        
        return stacking_clf, test_acc, test_f1
    
    def save_models(self, save_dir='/Users/semihtekay/MLOPS/models'):
        """Modelleri kaydet"""
        save_dir = Path(save_dir)
        save_dir.mkdir(exist_ok=True)
        
        print(f"\n💾 Modeller kaydediliyor: {save_dir}")
        
        # Best model
        with open(save_dir / 'best_model.pkl', 'wb') as f:
            pickle.dump(self.best_model, f)
        print("   ✅ best_model.pkl")
        
        # Feature engineer
        with open(save_dir / 'feature_engineer.pkl', 'wb') as f:
            pickle.dump(self.feature_engineer, f)
        print("   ✅ feature_engineer.pkl")
        
        # Scaler
        with open(save_dir / 'scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        print("   ✅ scaler.pkl")
        
        # Individual models
        for name, model in self.models.items():
            filename = name.lower().replace(' ', '_') + '.pkl'
            with open(save_dir / filename, 'wb') as f:
                pickle.dump(model, f)
            print(f"   ✅ {filename}")
        
        print(f"\n   🎉 Tüm modeller kaydedildi!")
        

def main():
    """Ana eğitim pipeline'ı"""
    print("=" * 80)
    print("⭐ YILDIZ SINIFLANDIRMA - GELİŞMİŞ ML MODEL EĞİTİMİ ⭐")
    print("=" * 80)
    print(f"Başlangıç zamanı: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    
    # Pipeline oluştur
    pipeline = StarClassificationPipeline(random_state=42)
    
    # Veri yükle
    df = pipeline.load_data()
    
    # Veri hazırla
    X_train, X_test, y_train, y_test = pipeline.prepare_data(df, test_size=0.2)
    
    # SMOTE uygula
    X_train_resampled, y_train_resampled = pipeline.apply_smote()
    
    # Modelleri oluştur
    pipeline.build_models()
    
    # Modelleri eğit
    results = pipeline.train_individual_models(X_train_resampled, y_train_resampled)
    
    # Sonuçları görselleştir
    print("\n📊 MODEL KARŞILAŞTIRMASI")
    print("=" * 80)
    results_df = pd.DataFrame(results).T
    results_df = results_df.drop(columns=['model'])
    print(results_df.to_string())
    
    # En iyi individual model
    best_individual = results_df['test_accuracy'].idxmax()
    print(f"\n🥇 En iyi individual model: {best_individual} ({results_df.loc[best_individual, 'test_accuracy']:.4f})")
    
    # Ensemble model
    ensemble_model, ensemble_acc, ensemble_f1 = pipeline.build_ensemble(
        X_train_resampled, y_train_resampled
    )
    
    # Ensemble vs Individual karşılaştırma
    print(f"\n🏆 ENSEMBLE vs EN İYİ INDIVIDUAL")
    print(f"   Individual: {results_df.loc[best_individual, 'test_accuracy']:.4f}")
    print(f"   Ensemble:   {ensemble_acc:.4f}")
    print(f"   Fark:       {(ensemble_acc - results_df.loc[best_individual, 'test_accuracy']):.4f}")
    
    # Modelleri kaydet
    pipeline.save_models()
    
    print("\n" + "=" * 80)
    print("✨ EĞİTİM TAMAMLANDI!")
    print(f"Bitiş zamanı: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    
    return pipeline, results, ensemble_model


if __name__ == "__main__":
    pipeline, results, ensemble_model = main()
