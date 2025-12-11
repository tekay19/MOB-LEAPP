"""
Prediction Pipeline for Star Classification
Yeni yıldızları sınıflandırma
"""

import pickle
import pandas as pd
import numpy as np
from pathlib import Path


class StarClassifier:
    """Yıldız sınıflandırıcı - Kolay kullanım için wrapper"""
    
    # Yıldız tipleri açıklaması
    STAR_TYPES = {
        0: "Brown Dwarf (Kahverengi Cüce) - En düşük kütleli yıldız türü",
        1: "Red Dwarf (Kırmızı Cüce) - Küçük, soğuk, uzun ömürlü yıldızlar",
        2: "White Dwarf (Beyaz Cüce) - Yıldız kalıntısı, yüksek yoğunluklu",
        3: "Main Sequence (Ana Dizi) - Güneş gibi hidrojen yakan yıldızlar",
        4: "Supergiant (Süperdev) - Çok büyük ve parlak yıldızlar",
        5: "Hypergiant (Hiperdev) - En büyük ve en parlak yıldız türü"
    }
    
    def __init__(self, model_dir='/Users/semihtekay/MLOPS/models'):
        """
        Args:
            model_dir: Kaydedilmiş modellerin bulunduğu dizin
        """
        self.model_dir = Path(model_dir)
        self.model = None
        self.feature_engineer = None
        self.scaler = None
        self._load_models()
    
    def _load_models(self):
        """Modelleri ve pipeline bileşenlerini yükle"""
        print("🚀 Yıldız Sınıflandırıcı başlatılıyor...")
        
        with open(self.model_dir / 'best_model.pkl', 'rb') as f:
            self.model = pickle.load(f)
        
        with open(self.model_dir / 'feature_engineer.pkl', 'rb') as f:
            self.feature_engineer = pickle.load(f)
        
        with open(self.model_dir / 'scaler.pkl', 'rb') as f:
            self.scaler = pickle.load(f)
        
        print("   ✅ Modeller yüklendi!")
    
    def predict_single(self, temperature, luminosity, radius, abs_magnitude, color, spectral_class):
        """
        Tek bir yıldızı sınıflandır
        
        Args:
            temperature: Yüzey sıcaklığı (Kelvin)
            luminosity: Parlaklık (Güneşe göre göreceli)
            radius: Yarıçap (Güneş yarıçapına göre göreceli)
            abs_magnitude: Mutlak parlaklık
            color: Renk (ör: 'Red', 'Blue', 'White')
            spectral_class: Spektral sınıf (ör: 'M', 'O', 'B', 'A', 'F', 'G', 'K')
        
        Returns:
            dict: Tahmin sonuçları (tip, isim, güven skorları)
        """
        # DataFrame oluştur
        data = pd.DataFrame({
            'Temperature': [temperature],
            'L': [luminosity],
            'R': [radius],
            'A_M': [abs_magnitude],
            'Color': [color],
            'Spectral_Class': [spectral_class],
            'Type': [0]  # Dummy, transform için gerekli
        })
        
        return self.predict(data)
    
    def predict(self, df):
        """
        DataFrame ile yıldızları sınıflandır
        
        Args:
            df: pandas DataFrame with columns: Temperature, L, R, A_M, Color, Spectral_Class
        
        Returns:
            list of dict: Her yıldız için tahmin sonuçları
        """
        # Feature engineering
        df_engineered = self.feature_engineer.transform(df)
        
        # Kategorik kolonları ve Type'ı çıkar
        df_engineered = df_engineered.drop(columns=['Color', 'Spectral_Class', 'Type'], errors='ignore')
        
        # Scaling
        X_scaled = self.scaler.transform(df_engineered)
        
        # Tahmin
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        # Sonuçları formatla
        results = []
        for i, (pred, proba) in enumerate(zip(predictions, probabilities)):
            result = {
                'star_index': i,
                'predicted_type': int(pred),
                'type_name': self.STAR_TYPES[pred],
                'confidence': float(proba[pred] * 100),
                'all_probabilities': {
                    self.STAR_TYPES[j]: float(proba[j] * 100) 
                    for j in range(len(proba))
                }
            }
            results.append(result)
        
        return results
    
    def predict_from_csv(self, csv_path):
        """
        CSV dosyasından yıldızları sınıflandır
        
        Args:
            csv_path: CSV dosya yolu
        
        Returns:
            list of dict: Tahmin sonuçları
        """
        df = pd.read_csv(csv_path)
        
        # Type kolonu yoksa ekle (dummy)
        if 'Type' not in df.columns:
            df['Type'] = 0
        
        return self.predict(df)


def demo():
    """Demo: Farklı yıldız örnekleri ile tahmin"""
    print("=" * 80)
    print("⭐ YILDIZ SINIFLANDIRMA - TAHMIN DEMOsu")
    print("=" * 80)
    print()
    
    # Classifier oluştur
    classifier = StarClassifier()
    
    print("\n🔮 ÖRNEK YILDIZLAR İLE TAHMİN YAPILIYOR...")
    print("=" * 80)
    
    # Örnek yıldızlar
    examples = [
        {
            "name": "Proxima Centauri (Bilinen en yakın yıldız)",
            "temperature": 3042,
            "luminosity": 0.0017,
            "radius": 0.154,
            "abs_magnitude": 15.49,
            "color": "Red",
            "spectral_class": "M"
        },
        {
            "name": "Sirius A (Gece gökyüzünün en parlak yıldızı)",
            "temperature": 9940,
            "luminosity": 25.4,
            "radius": 1.711,
            "abs_magnitude": 1.42,
            "color": "Blue-White",
            "spectral_class": "A"
        },
        {
            "name": "Betelgeuse (Orion takımyıldızındaki dev yıldız)",
            "temperature": 3500,
            "luminosity": 126000,
            "radius": 887,
            "abs_magnitude": -5.85,
            "color": "Red",
            "spectral_class": "M"
        },
        {
            "name": "Güneş (Solar System)",
            "temperature": 5778,
            "luminosity": 1.0,
            "radius": 1.0,
            "abs_magnitude": 4.83,
            "color": "White",  # White rengi eğitim setinde var
            "spectral_class": "G"
        }
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"\n🌟 YILDIZ {i}: {example['name']}")
        print("-" * 80)
        print(f"   Sıcaklık: {example['temperature']:,} K")
        print(f"   Parlaklık: {example['luminosity']} L☉")
        print(f"   Yarıçap: {example['radius']} R☉")
        print(f"   Mutlak Parlaklık: {example['abs_magnitude']}")
        print(f"   Renk: {example['color']}")
        print(f"   Spektral Sınıf: {example['spectral_class']}")
        
        # Tahmin
        result = classifier.predict_single(
            temperature=example['temperature'],
            luminosity=example['luminosity'],
            radius=example['radius'],
            abs_magnitude=example['abs_magnitude'],
            color=example['color'],
            spectral_class=example['spectral_class']
        )
        
        pred = result[0]
        print(f"\n   🎯 TAHMİN: {pred['type_name']}")
        print(f"   📊 Güven Skoru: {pred['confidence']:.2f}%")
        
        # Top 3 probability
        probs = sorted(pred['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:3]
        print(f"\n   📈 En Olası 3 Tür:")
        for rank, (star_type, prob) in enumerate(probs, 1):
            print(f"      {rank}. {star_type.split('-')[0].strip():20s} - {prob:6.2f}%")
    
    print("\n" + "=" * 80)
    print("✨ DEMO TAMAMLANDI!")
    print("=" * 80)
    
    return classifier


if __name__ == "__main__":
    classifier = demo()
    
    print("\n💡 KULLANIM ÖRNEĞİ:")
    print("=" * 80)
    print("""
# Python'da kullanım:

from predict import StarClassifier

# Classifier oluştur
classifier = StarClassifier()

# Tek yıldız tahmini
result = classifier.predict_single(
    temperature=5778,
    luminosity=1.0,
    radius=1.0,
    abs_magnitude=4.83,
    color='Yellow',
    spectral_class='G'
)

print(result[0]['type_name'])
print(f"Güven: {result[0]['confidence']:.2f}%")

# CSV dosyasından toplu tahmin
results = classifier.predict_from_csv('my_stars.csv')
for r in results:
    print(f"Yıldız {r['star_index']}: {r['type_name']}")
    """)
