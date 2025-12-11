# 🌟 Star Classification - Advanced Machine Learning Project

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Accuracy](https://img.shields.io/badge/accuracy-100%25-brightgreen.svg)

Yıldızların fiziksel özelliklerinden (sıcaklık, parlaklık, yarıçap) yola çıkarak türlerini **%100 doğrulukla** sınıflandıran gelişmiş bir makine öğrenmesi projesi.

## 📋 İçindekiler

- [Proje Hakkında](#-proje-hakkında)
- [Özellikler](#-özellikler)
- [Veri Seti](#-veri-seti)
- [Kurulum](#-kurulum)
- [Kullanım](#-kullanım)
- [Proje Yapısı](#-proje-yapısı)
- [Model Mimarisi](#-model-mimarisi)
- [Sonuçlar](#-sonuçlar)
- [Katkıda Bulunma](#-katkıda-bulunma)

---

## 🎯 Proje Hakkında

Bu proje, **astronomi fiziği** bilgisini makine öğrenmesi ile birleştirerek yıldızları 6 farklı kategoriye sınıflandırır:

- **Type 0**: Brown Dwarf (Kahverengi Cüce)
- **Type 1**: Red Dwarf (Kırmızı Cüce)
- **Type 2**: White Dwarf (Beyaz Cüce)
- **Type 3**: Main Sequence (Ana Dizi - Güneş gibi)
- **Type 4**: Supergiant (Süperdev)
- **Type 5**: Hypergiant (Hiperdev)

### 🏆 Başarım Metrikleri

| Metrik | Değer |
|--------|-------|
| **Test Accuracy** | **100%** |
| **F1-Score** | 1.0000 |
| **Precision** | 1.0000 |
| **Recall** | 1.0000 |
| **ROC-AUC** | 1.0000 |
| **CV Score** | 98.4% ±1.3% |

---

## ✨ Özellikler

- 🔬 **Fizik Tabanlı Feature Engineering**: Hertzsprung-Russell diagram, Stefan-Boltzmann yasası, Wien yasası
- 🤖 **5 Farklı ML Modeli**: Random Forest, XGBoost, LightGBM, CatBoost, Neural Network
- 🎯 **Ensemble Learning**: Stacking ile model kombinasyonu
- ⚖️ **Class Imbalance Çözümü**: SMOTE ile sentetik veri üretimi
- 📊 **Kapsamlı Görselleştirmeler**: Confusion matrix, ROC curves, feature importance
- 🔮 **Kolay Tahmin API'si**: Tek satırda yıldız sınıflandırma

---

## 📊 Veri Seti

**Kaynak**: [Kaggle - Star Type Classification](https://www.kaggle.com/datasets/brsdincer/star-type-classification)

### Özellikler:

| Özellik | Açıklama | Birim |
|---------|----------|-------|
| `Temperature` | Yüzey sıcaklığı | Kelvin (K) |
| `L` | Parlaklık | Güneşe göre göreceli (L☉) |
| `R` | Yarıçap | Güneş yarıçapına göre (R☉) |
| `A_M` | Mutlak parlaklık | Magnitude |
| `Color` | Renk | Kategorik (Red, Blue, White, vb.) |
| `Spectral_Class` | Spektral sınıf | O, B, A, F, G, K, M |
| `Type` | Yıldız türü (hedef) | 0-5 |

**İstatistikler**:
- Toplam örnekler: 240
- Özellik sayısı: 7 (orijinal) → 26 (feature engineering sonrası)
- Eksik veri: Yok ✅
- Sınıf dağılımı: Dengesiz (SMOTE ile çözüldü)

---

## 🚀 Kurulum

### Gereksinimler

- Python 3.8+
- pip

### Adım 1: Repository'yi Klonla

```bash
git clone https://github.com/tekay19/MOB-LEAPP.git
cd MOB-LEAPP
```

### Adım 2: Sanal Ortam Oluştur (Opsiyonel)

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# veya
.venv\Scripts\activate  # Windows
```

### Adım 3: Bağımlılıkları Yükle

```bash
pip install -r requirements.txt
```

---

## 💻 Kullanım

### 1️⃣ Veri Setini İndir

```bash
python download_data.py
```

### 2️⃣ Veriyi Keşfet (EDA)

```bash
python explore_data.py
```

**Çıktılar**: `correlation_matrix.png`, `target_distribution.png`

### 3️⃣ Modeli Eğit

```bash
python train_advanced_model.py
```

**Çıktılar**:
- `models/best_model.pkl` - Ensemble model
- `models/random_forest.pkl`, `xgboost.pkl`, vb.
- `models/feature_engineer.pkl`, `scaler.pkl`

**Eğitim süresi**: ~30 saniye

### 4️⃣ Modeli Değerlendir

```bash
python model_evaluation.py
```

**Çıktılar**: `confusion_matrix.png`, `roc_curves.png`, `feature_importance.png`

### 5️⃣ Tahmin Yap

```bash
python predict.py
```

**Python API Kullanımı**:

```python
from predict import StarClassifier

# Classifier oluştur
classifier = StarClassifier()

# Tek yıldız tahmini
result = classifier.predict_single(
    temperature=5778,      # Kelvin
    luminosity=1.0,        # Güneşe göre
    radius=1.0,            # Güneş yarıçapına göre
    abs_magnitude=4.83,
    color='White',
    spectral_class='G'
)

print(result[0]['type_name'])
# Output: Main Sequence (Ana Dizi) - Güneş gibi hidrojen yakan yıldızlar

print(f"Güven: {result[0]['confidence']:.2f}%")
# Output: Güven: 97.33%
```

**CSV'den Toplu Tahmin**:

```python
results = classifier.predict_from_csv('my_stars.csv')

for r in results:
    print(f"{r['star_index']}: {r['type_name']} ({r['confidence']:.1f}%)")
```

---

## 📁 Proje Yapısı

```
MOB-LEAPP/
│
├── 📄 download_data.py          # Kaggle'dan veri seti indirme
├── 📄 explore_data.py           # Keşifsel veri analizi (EDA)
├── 📄 feature_engineering.py    # Fizik tabanlı özellik mühendisliği
├── 📄 train_advanced_model.py   # Model eğitimi ve ensemble
├── 📄 model_evaluation.py       # Model değerlendirme ve görselleştirme
├── 📄 predict.py                # Tahmin API'si
│
├── 📂 models/                   # Kaydedilmiş modeller
│   ├── best_model.pkl           # Stacking ensemble (EN İYİ)
│   ├── random_forest.pkl
│   ├── xgboost.pkl
│   ├── lightgbm.pkl
│   ├── catboost.pkl
│   ├── neural_network.pkl
│   ├── feature_engineer.pkl
│   └── scaler.pkl
│
├── 📂 visualizations/           # Görseller
│   ├── correlation_matrix.png
│   ├── target_distribution.png
│   ├── confusion_matrix.png
│   ├── roc_curves.png
│   ├── classification_report.png
│   └── feature_importance.png
│
├── 📄 requirements.txt          # Python bağımlılıkları
├── 📄 README.md                 # Bu dosya
└── 📄 .gitignore               # Git ignore kuralları
```

### 📝 Dosya Açıklamaları

#### `download_data.py`
Kaggle API kullanarak "Star Type Classification" veri setini otomatik olarak indirir.

**Ana fonksiyonlar**:
- Kagglehub ile veri seti indirme
- Dosya yolu çıktısı

---

#### `explore_data.py`
Veri setinin detaylı analizini yapar ve görselleştirmeler oluşturur.

**Ana fonksiyonlar**:
- Veri setini yükleme ve genel istatistikler
- Korelasyon matrisi hesaplama ve görselleştirme
- Hedef değişken dağılımı (bar plot, pie chart)
- Eksik veri analizi
- İstatistiksel özet (mean, std, min, max)

**Çıktılar**:
- `correlation_matrix.png`: Özellikler arası korelasyon ısı haritası
- `target_distribution.png`: Yıldız türlerinin dağılımı

---

#### `feature_engineering.py`
Astronomi fiziği bilgisini kullanarak 7 orijinal özellikten 26 özellik oluşturur.

**Ana sınıf**: `StarFeatureEngineer`

**Oluşturulan özellikler**:

1. **Fizik Yasaları**:
   - `HR_Position`: Hertzsprung-Russell diyagram konumu
   - `Stefan_Boltzmann_Ratio`: L / (R² × T⁴)
   - `Surface_Brightness`: L / R²
   - `Wien_Peak`: 2.898×10⁶ / T (nm)

2. **Logaritmik Transformasyonlar**:
   - `Log_Temperature`, `Log_Luminosity`, `Log_Radius`

3. **Domain-Specific Features**:
   - `Density_Indicator`: A_M / R³
   - `Energy_Efficiency`: L / T
   - `Evolutionary_Stage`: log(L) / log(T)

4. **Etkileşim Özellikleri**:
   - Temperature × Luminosity
   - Temperature × Radius
   - Luminosity × Radius
   - Radius × Absolute Magnitude

**Metodlar**:
- `engineer_physics_features()`: Fizik tabanlı özellikler
- `encode_categorical()`: Kategorik değişkenleri sayısala çevirme
- `create_interaction_features()`: Etkileşim özellikleri
- `fit_transform()`: Tüm pipeline'ı uygulama

---

#### `train_advanced_model.py`
5 farklı ML modeli eğitir ve ensemble (stacking) ile birleştirir.

**Ana sınıf**: `StarClassificationPipeline`

**Eğitilen Modeller**:

1. **Random Forest** (n_estimators=200, max_depth=15)
2. **XGBoost** (n_estimators=200, max_depth=8, learning_rate=0.1)
3. **LightGBM** (n_estimators=200, max_depth=8)
4. **CatBoost** (iterations=200, depth=8)
5. **Neural Network** (MLP: 128-64-32, ReLU, Adam)

**Ensemble**: Stacking Classifier
- Base estimators: RF, XGB, LGB, CB
- Meta-learner: Logistic Regression
- Cross-validation: 5-fold stratified

**Pipeline adımları**:
1. Veri yükleme
2. Feature engineering (26 özellik)
3. Train-test split (80/20, stratified)
4. SMOTE ile class balancing
5. Özellik scaling (StandardScaler)
6. Individual modelleri eğitme
7. Ensemble model oluşturma
8. Modelleri kaydetme

**Çıktılar**:
- Model performans karşılaştırması (tablo)
- 8 adet .pkl dosyası (modeller + pipeline)

---

#### `model_evaluation.py`
Eğitilen modelin performansını değerlendirir ve görselleştirir.

**Ana sınıf**: `ModelEvaluator`

**Değerlendirme Metrikleri**:
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- ROC Curves (multi-class)
- Classification Report
- Feature Importance (Random Forest)

**Görselleştirmeler**:
1. **Confusion Matrix**: Hangi sınıfların doğru/yanlış tahmin edildiği
2. **Classification Report**: Sınıf bazında precision, recall, F1
3. **ROC Curves**: Her sınıf için ROC eğrisi ve AUC skorları
4. **Feature Importance**: En önemli 15 özellik (barh plot)

**Metodlar**:
- `load_pipeline()`: Kaydedilmiş modelleri yükleme
- `prepare_test_data()`: Test verisi hazırlama
- `plot_confusion_matrix()`: Confusion matrix görselleştirme
- `plot_roc_curves()`: Multi-class ROC curves
- `plot_feature_importance()`: Özellik önem sıralaması

---

#### `predict.py`
Yeni yıldızları sınıflandırmak için kullanıcı dostu API.

**Ana sınıf**: `StarClassifier`

**Metodlar**:

1. `predict_single()`: Tek yıldız tahmini
   ```python
   result = classifier.predict_single(
       temperature=3042,
       luminosity=0.0017,
       radius=0.154,
       abs_magnitude=15.49,
       color='Red',
       spectral_class='M'
   )
   ```

2. `predict()`: DataFrame ile toplu tahmin
   ```python
   results = classifier.predict(df)
   ```

3. `predict_from_csv()`: CSV dosyasından tahmin
   ```python
   results = classifier.predict_from_csv('stars.csv')
   ```

**Demo örnekleri**:
- ✅ Proxima Centauri → Red Dwarf (90.04%)
- ✅ Sirius A → Main Sequence (97.43%)
- ✅ Betelgeuse → Hypergiant (95.10%)
- ✅ Güneş → Main Sequence (97.33%)

---

## 🧠 Model Mimarisi

### Feature Engineering Pipeline

```
Orijinal Veri (7 features)
    ↓
Fizik Tabanlı Özellikler (12 yeni özellik)
    ├── HR_Position
    ├── Stefan_Boltzmann_Ratio
    ├── Surface_Brightness
    ├── Log transformations
    └── Domain features
    ↓
Kategorik Encoding (2 encoded)
    ├── Color_Encoded
    └── Spectral_Class_Encoded
    ↓
Etkileşim Özellikleri (5 yeni)
    ├── Temp × Luminosity
    ├── Temp × Radius
    └── ...
    ↓
26 Toplam Özellik
```

### ML Pipeline

```
Veri (240 örnekler, 26 özellik)
    ↓
Train-Test Split (192/48, stratified)
    ↓
SMOTE (Class balancing)
    ↓
StandardScaler (Feature scaling)
    ↓
┌────────────────────────────────────┐
│   5 Base Models (Parallel)         │
├────────────────────────────────────┤
│  • Random Forest → 100% accuracy   │
│  • XGBoost       → 100% accuracy   │
│  • LightGBM      → 100% accuracy   │
│  • CatBoost      → 100% accuracy   │
│  • Neural Network→ 77% accuracy    │
└────────────────────────────────────┘
    ↓
Stacking Ensemble
    ├── Meta-learner: Logistic Regression
    └── CV: 5-fold stratified
    ↓
Final Model → 100% Test Accuracy
```

---

## 📈 Sonuçlar

### Model Karşılaştırması

| Model | Train Acc | Test Acc | F1-Score | CV Score (±std) |
|-------|-----------|----------|----------|-----------------|
| Random Forest | 100% | **100%** | 1.000 | 97.4% ±2.9% |
| XGBoost | 100% | **100%** | 1.000 | 98.4% ±2.1% |
| LightGBM | 100% | **100%** | 1.000 | 98.4% ±1.3% |
| CatBoost | 100% | **100%** | 1.000 | 98.4% ±1.3% |
| Neural Network | 77.1% | 77.1% | 0.713 | 72.9% ±6.2% |
| **Ensemble** | **100%** | **100%** | **1.000** | **98.4% ±1.3%** |

### Confusion Matrix

```
              Predicted
           0   1   2   3   4   5
Actual 0  [8] [0] [0] [0] [0] [0]
       1  [0] [8] [0] [0] [0] [0]
       2  [0] [0] [8] [0] [0] [0]
       3  [0] [0] [0] [8] [0] [0]
       4  [0] [0] [0] [0] [8] [0]
       5  [0] [0] [0] [0] [0] [8]
```

**Mükemmel diagonal!** Tüm tahminler %100 doğru.

### En Önemli Özellikler

1. 🥇 **HR_Position** (Hertzsprung-Russell diyagram)
2. 🥈 **Log_Luminosity** (Logaritmik parlaklık)
3. 🥉 **Surface_Brightness** (Yüzey parlaklığı)
4. **Temperature** (Sıcaklık)
5. **Spectral_Class_Encoded** (Spektral sınıf)

> 💡 **Insight**: Fizik tabanlı özellikler en yüksek öneme sahip!

---

## 🔬 Teknik Detaylar

### Kullanılan Teknolojiler

- **Dil**: Python 3.8+
- **ML Framework**: scikit-learn 1.0+
- **Gradient Boosting**: XGBoost, LightGBM, CatBoost
- **Deep Learning**: scikit-learn MLPClassifier
- **Veri İşleme**: pandas, numpy
- **Görselleştirme**: matplotlib, seaborn
- **Imbalanced Data**: imbalanced-learn (SMOTE)

### Hyperparameters

**Random Forest**:
- n_estimators: 200
- max_depth: 15
- min_samples_split: 5
- class_weight: balanced

**XGBoost**:
- n_estimators: 200
- max_depth: 8
- learning_rate: 0.1
- subsample: 0.8

**Neural Network**:
- Layers: 128 → 64 → 32
- Activation: ReLU
- Optimizer: Adam
- Early stopping: True

---

## 🎓 Ne Öğrendik?

1. **Feature Engineering Gücü**: Domain knowledge (astronomi fiziği) ile oluşturulan özellikler raw data'dan çok daha etkili.

2. **Ensemble Learning**: Birden fazla modeli birleştirmek tek modelden daha güvenilir sonuçlar verir.

3. **SMOTE Etkisi**: Dengesiz veri setlerinde synthetic oversampling kritik önem taşır.

4. **Cross-Validation**: Model overfitting'ini önlemek için mutlaka gerekli.

5. **Fizik Yasaları**: Stefan-Boltzmann, Wien yasası, HR diagram gibi fizik ilkeleri ML performansını artırır.

---

## 🤝 Katkıda Bulunma

Katkılarınızı bekliyoruz! Lütfen şu adımları takip edin:

1. Fork edin
2. Feature branch oluşturun (`git checkout -b feature/amazing-feature`)
3. Commit yapın (`git commit -m 'Add amazing feature'`)
4. Push edin (`git push origin feature/amazing-feature`)
5. Pull Request açın

---

## 📝 License

Bu proje MIT lisansı altında lisanslanmıştır. Detaylar için `LICENSE` dosyasına bakın.

---

## 👨‍💻 Geliştirici

**Semih Tekay**
- GitHub: [@tekay19](https://github.com/tekay19)

---

## 🙏 Teşekkürler

- Kaggle ve dataset sahibi [@brsdincer](https://www.kaggle.com/brsdincer)
- scikit-learn, XGBoost, LightGBM, CatBoost geliştiricileri
- Astronomi ve astrofizik topluluğu

---

## 📚 Referanslar

1. [Hertzsprung-Russell Diagram](https://en.wikipedia.org/wiki/Hertzsprung%E2%80%93Russell_diagram)
2. [Stefan-Boltzmann Law](https://en.wikipedia.org/wiki/Stefan%E2%80%93Boltzmann_law)
3. [Wien's Displacement Law](https://en.wikipedia.org/wiki/Wien%27s_displacement_law)
4. [SMOTE: Synthetic Minority Over-sampling Technique](https://arxiv.org/abs/1106.1813)
5. [Stacking Ensemble Learning](https://en.wikipedia.org/wiki/Ensemble_learning#Stacking)

---

<div align="center">

**⭐ Bu projeyi beğendiyseniz bir yıldız bırakmayı unutmayın! ⭐**

Made with ❤️ and ☕ by Semih Tekay

</div>
