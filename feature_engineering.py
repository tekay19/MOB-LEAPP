"""
Feature Engineering Module for Star Classification
Astronomi fiziği bilgisini kullanarak yeni özellikler oluşturur
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures


class StarFeatureEngineer:
    """Yıldız verisi için gelişmiş feature engineering"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
        
    def engineer_physics_features(self, df):
        """
        Astronomi fiziğine dayalı yeni özellikler oluştur
        
        Hertzsprung-Russell (H-R) Diagram ilişkilerini kullanır:
        - Stefan-Boltzmann yasası: L = 4π R² σ T⁴
        - Absolute magnitude ve parlaklık ilişkisi
        """
        df_new = df.copy()
        
        # 1. Hertzsprung-Russell diagram konumu
        # Sıcaklık ve parlaklık kombinasyonu - yıldız evriminin göstergesi
        df_new['HR_Position'] = np.log10(df_new['Temperature']) * np.log10(df_new['L'])
        
        # 2. Stefan-Boltzmann oranı (teorik vs gerçek parlaklık)
        # L ∝ R² * T⁴
        df_new['Stefan_Boltzmann_Ratio'] = (df_new['L']) / (df_new['R']**2 * df_new['Temperature']**4)
        
        # 3. Yüzey parlaklığı (Surface brightness)
        # Birim alandan yayılan enerji
        df_new['Surface_Brightness'] = df_new['L'] / (df_new['R']**2)
        
        # 4. Sıcaklık kategorisi (logaritmik)
        df_new['Log_Temperature'] = np.log10(df_new['Temperature'])
        df_new['Log_Luminosity'] = np.log10(df_new['L'] + 1e-10)  # Sıfır bölme önlemi
        df_new['Log_Radius'] = np.log10(df_new['R'] + 1e-10)
        
        # 5. Yoğunluk göstergesi (Density indicator)
        # Kütle/Hacim yaklaşımı (R³)
        df_new['Density_Indicator'] = df_new['A_M'] / (df_new['R']**3 + 1e-10)
        
        # 6. Enerji verimliliği
        # Birim sıcaklık başına parlaklık
        df_new['Energy_Efficiency'] = df_new['L'] / (df_new['Temperature'] + 1e-10)
        
        # 7. Spektral enerji dağılımı
        # Wien yasası: λ_max ∝ 1/T
        df_new['Wien_Peak'] = 2.898e6 / (df_new['Temperature'] + 1e-10)  # nanometre cinsinden
        
        # 8. Parlaklık sınıfı göstergesi
        # Absolute magnitude ve yarıçap ilişkisi
        df_new['Luminosity_Class_Indicator'] = df_new['A_M'] * df_new['R']
        
        # 9. Sıcaklık-Renk tutarlılığı
        # Yüksek sıcaklık = mavi, düşük sıcaklık = kırmızı
        temp_normalized = (df_new['Temperature'] - df_new['Temperature'].min()) / \
                         (df_new['Temperature'].max() - df_new['Temperature'].min())
        df_new['Temp_Color_Factor'] = temp_normalized
        
        # 10. Evrimsel aşama göstergesi
        # L/T oranı yıldızın yaşını ve evrim aşamasını gösterebilir
        df_new['Evolutionary_Stage'] = np.log10(df_new['L'] + 1) / np.log10(df_new['Temperature'])
        
        return df_new
    
    def encode_categorical(self, df, categorical_cols=['Color', 'Spectral_Class']):
        """Kategorik değişkenleri encode et"""
        df_new = df.copy()
        
        for col in categorical_cols:
            if col in df_new.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df_new[f'{col}_Encoded'] = self.label_encoders[col].fit_transform(df_new[col])
                else:
                    df_new[f'{col}_Encoded'] = self.label_encoders[col].transform(df_new[col])
                    
        return df_new
    
    def create_interaction_features(self, df, numeric_cols):
        """
        Önemli nümerik özellikler arasında etkileşim özellikleri oluştur
        Örnek: Temperature * Luminosity, Radius * A_M, vb.
        """
        df_new = df.copy()
        
        # Manuel olarak astronomi açısından anlamlı etkileşimler
        interactions = {
            'Temp_x_Luminosity': ['Temperature', 'L'],
            'Temp_x_Radius': ['Temperature', 'R'],
            'Luminosity_x_Radius': ['L', 'R'],
            'Radius_x_AbsMag': ['R', 'A_M'],
            'Temp_x_AbsMag': ['Temperature', 'A_M'],
        }
        
        for name, (col1, col2) in interactions.items():
            if col1 in df_new.columns and col2 in df_new.columns:
                df_new[name] = df_new[col1] * df_new[col2]
        
        return df_new
    
    def fit_transform(self, df, target_col='Type'):
        """Tüm feature engineering pipeline'ını uygula"""
        print("🔧 Feature Engineering başlıyor...")
        print(f"   Orijinal özellik sayısı: {df.shape[1]}")
        
        # 1. Fizik tabanlı özellikler
        df_engineered = self.engineer_physics_features(df)
        print(f"   Fizik özellikleri eklendi: {df_engineered.shape[1]} özellik")
        
        # 2. Kategorik encoding
        df_engineered = self.encode_categorical(df_engineered)
        print(f"   Kategorik encoding yapıldı: {df_engineered.shape[1]} özellik")
        
        # 3. Etkileşim özellikleri
        numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        df_engineered = self.create_interaction_features(df_engineered, numeric_cols)
        print(f"   Etkileşim özellikleri eklendi: {df_engineered.shape[1]} özellik")
        
        # 4. Sonsuz ve NaN değerleri temizle
        df_engineered = df_engineered.replace([np.inf, -np.inf], np.nan)
        
        # NaN değerlerini median ile doldur (sadece numeric kolonlar)
        numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df_engineered[col].isnull().any():
                df_engineered[col].fillna(df_engineered[col].median(), inplace=True)
        
        print(f"   ✅ Feature engineering tamamlandı: {df_engineered.shape[1]} toplam özellik")
        
        return df_engineered
    
    def transform(self, df):
        """Yeni veriye aynı transformasyonları uygula (fitted parametrelerle)"""
        df_engineered = self.engineer_physics_features(df)
        df_engineered = self.encode_categorical(df_engineered)
        
        numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns.tolist()
        df_engineered = self.create_interaction_features(df_engineered, numeric_cols)
        
        df_engineered = df_engineered.replace([np.inf, -np.inf], np.nan)
        numeric_cols = df_engineered.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if df_engineered[col].isnull().any():
                df_engineered[col].fillna(df_engineered[col].median(), inplace=True)
                
        return df_engineered


def engineer_features(df, target_col='Type'):
    """
    Standalone function for feature engineering
    
    Args:
        df: pandas DataFrame with star data
        target_col: name of target column
        
    Returns:
        DataFrame with engineered features
    """
    engineer = StarFeatureEngineer()
    return engineer.fit_transform(df, target_col=target_col)


if __name__ == "__main__":
    # Test
    from pathlib import Path
    
    data_path = Path.home() / ".cache/kagglehub/datasets/brsdincer/star-type-classification/versions/1/Stars.csv"
    df = pd.read_csv(data_path)
    
    print("=" * 80)
    print("FEATURE ENGINEERING TEST")
    print("=" * 80)
    
    df_engineered = engineer_features(df)
    
    print("\n📊 Yeni Özellikler:")
    print(df_engineered.columns.tolist())
    print(f"\nŞekil: {df_engineered.shape}")
    print("\nİlk 3 satır:")
    print(df_engineered.head(3))
