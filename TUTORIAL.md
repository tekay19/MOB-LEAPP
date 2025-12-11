# 🎓 Machine Learning Tutorial - Star Classification
## Sıfırdan İleri Seviye ML Modeli Geliştirme Rehberi

Bu doküman, hiçbir ML kodu yazmamış birini, bu projedeki tüm kodları anlayıp yazabilecek seviyeye getirecek şekilde tasarlanmıştır.

---

## 📚 İçindekiler

1. [Temel Konseptler](#1-temel-konseptler)
2. [Python Temelleri](#2-python-temelleri)
3. [Veri Analizi (Pandas & NumPy)](#3-veri-analizi)
4. [Feature Engineering](#4-feature-engineering)
5. [Machine Learning Modelleri](#5-machine-learning-modelleri)
6. [Ensemble Learning](#6-ensemble-learning)
7. [Model Değerlendirme](#7-model-değerlendirme)
8. [Proje: Adım Adım Uygulama](#8-proje-adım-adım)

---

## 1. Temel Konseptler

### 1.1 Machine Learning Nedir?

**Basit Tanım:** Bilgisayarlara veri vererek öğrenmelerini sağlama sanatı.

**Analoji:** 
- **Geleneksel Program:** "Eğer sıcaklık > 5000K ise 'Main Sequence' de"
- **Machine Learning:** "İşte 1000 yıldız ve türleri, sen kuralları öğren!"

### 1.2 Supervised Learning (Denetimli Öğrenme)

**Tanım:** Etiketli verilerle öğrenme (X → y)

**Örnek:**
```python
# Girdiler (X)
X = [
    [5778, 1.0, 1.0],  # Güneş: sıcaklık, parlaklık, yarıçap
    [3042, 0.001, 0.15],  # Proxima: ...
]

# Çıktılar (y) - Bilinen etiketler
y = [3, 1]  # 3=Main Sequence, 1=Red Dwarf

# Model öğrenir: X → y
model.fit(X, y)

# Yeni tahmin
yeni_yildiz = [9000, 25, 2.0]
tahmin = model.predict(yeni_yildiz)  # 3 (Main Sequence)
```

### 1.3 Sınıflandırma vs Regresyon

| Sınıflandırma | Regresyon |
|---------------|-----------|
| Kategorik çıktı | Sayısal çıktı |
| "Bu hangi tür?" | "Kaç?" |
| Yıldız türü: 0,1,2,3.. | Fiyat: 100, 200, 350... |

**Bizim proje:** Sınıflandırma (6 sınıf: 0-5)

---

## 2. Python Temelleri

### 2.1 Kütüphaneleri İçe Aktarma

```python
# Veri işleme
import pandas as pd  # Tablo (DataFrame) işlemleri
import numpy as np   # Sayısal hesaplamalar, array'ler

# Görselleştirme
import matplotlib.pyplot as plt  # Grafik çizme
import seaborn as sns  # Gelişmiş görselleştirme

# Machine Learning
from sklearn.model_selection import train_test_split  # Veri bölme
from sklearn.preprocessing import StandardScaler  # Veri ölçeklendirme
from sklearn.ensemble import RandomForestClassifier  # ML modeli
```

**Neden farklı kütüphaneler?**
- `pandas`: Excel benzeri tablo işlemleri
- `numpy`: Hızlı matematiksel işlemler
- `sklearn`: ML algoritmaları hazır

### 2.2 Temel Veri Yapıları

```python
# Liste
temperatures = [5778, 3042, 9940]

# Dictionary
star = {
    'name': 'Sun',
    'temp': 5778,
    'type': 3
}

# NumPy Array (hızlı matematiksel işlemler)
temps_array = np.array([5778, 3042, 9940])
mean_temp = temps_array.mean()  # 6253.33

# Pandas DataFrame (tablo)
df = pd.DataFrame({
    'Temperature': [5778, 3042],
    'Type': [3, 1]
})
```

**DataFrame neden önemli?**
- SQL/Excel gibi tablo işlemleri
- Filtreleme, gruplama, birleştirme
- ML modelleri için ideal format

---

## 3. Veri Analizi

### 3.1 Veri Yükleme

```python
# CSV dosyasından veri okuma
df = pd.read_csv('Stars.csv')

# İlk 5 satıra bakma
print(df.head())

# Veri hakkında bilgi
print(df.info())  # Sütun tipleri, eksik veri
print(df.describe())  # İstatistiksel özet (mean, std, min, max)
```

### 3.2 Veri Keşfi (EDA - Exploratory Data Analysis)

**Adım 1: Boyut kontrolü**
```python
print(df.shape)  # (240, 7) - 240 satır, 7 sütun
```

**Adım 2: Eksik veri kontrolü**
```python
print(df.isnull().sum())
# Temperature    0
# L              0
# ...
```

**Adım 3: Hedef değişken dağılımı**
```python
print(df['Type'].value_counts())
# 0    40
# 1    32
# 2    28
# ...
```

**Adım 4: İstatistiksel özet**
```python
print(df['Temperature'].describe())
# mean: 10497.46
# std: 9552.42
# min: 1939.00
# max: 40000.00
```

### 3.3 Görselleştirme

**Histogram:**
```python
plt.figure(figsize=(10, 6))
plt.hist(df['Temperature'], bins=30, edgecolor='black')
plt.xlabel('Sıcaklık (K)')
plt.ylabel('Frekans')
plt.title('Yıldız Sıcaklıkları Dağılımı')
plt.show()
```

**Korelasyon Matrisi:**
```python
# Sayısal sütunlar arasındaki ilişki (-1 ile 1 arası)
corr = df.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0)
plt.title('Korelasyon Matrisi')
plt.show()
```

**Neden önemli?**
- Hangi özellikler birbirine benziyor?
- Hangileri hedef değişkenle ilişkili?
- Gereksiz özellikleri tespit et

---

## 4. Feature Engineering

### 4.1 Neden Feature Engineering?

**Problem:** Ham veriler bazen yeterli değildir.

**Çözüm:** Domain knowledge kullanarak yeni özellikler yaratmak.

**Örnek:**
```python
# Ham veri
temperature = 5778
luminosity = 1.0
radius = 1.0

# Yeni özellik: Stefan-Boltzmann yasası
# L = 4π R² σ T⁴
# Beklenen parlaklık
expected_L = (radius**2) * (temperature**4)
ratio = luminosity / expected_L  # Teorik vs gerçek

# Bu ratio yeni bir özelliktir ve modele bilgi verir!
```

### 4.2 Logaritmik Transformasyon

**Neden?**
- Çok geniş aralıklı verileri normalize eder
- Exponential ilişkileri linear hale getirir

```python
import numpy as np

# Orijinal
temps = [1000, 10000, 100000]  # Çok farklı

# Logaritmik
log_temps = np.log10(temps)  # [3, 4, 5] - Daha yakın

# Kod
df['Log_Temperature'] = np.log10(df['Temperature'])
```

### 4.3 Etkileşim Özellikleri

**Kavram:** İki özelliğin çarpımı yeni bilgi verebilir.

```python
# Temperature ve Luminosity ayrı ayrı yeterli olmayabilir
# Ama çarpımları önemli bir pattern gösterebilir

df['Temp_x_Lum'] = df['Temperature'] * df['L']

# Örnek: Yüksek sıcaklık + Yüksek parlaklık = Hypergiant
```

### 4.4 Kategorik Encoding

**Problem:** ML modelleri text anlamaz, sadece sayı!

```python
# Öncesi
colors = ['Red', 'Blue', 'White', 'Red']

# Sonrası (Label Encoding)
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
color_encoded = le.fit_transform(colors)
# [2, 0, 3, 2]  # Red=2, Blue=0, White=3

# Kod
df['Color_Encoded'] = le.fit_transform(df['Color'])
```

---

## 5. Machine Learning Modelleri

### 5.1 Train-Test Split

**Neden?**
- Modeli test etmek için görülmemiş veri gerekli
- Overfitting tespiti

```python
from sklearn.model_selection import train_test_split

# X: Özellikler, y: Hedef
X = df.drop('Type', axis=1)  # Type hariç tüm sütunlar
y = df['Type']  # Sadece Type

# 80% train, 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Train: {len(X_train)}, Test: {len(X_test)}")
# Train: 192, Test: 48
```

**Stratify neden?**
- Her sınıftan eşit oranda böler
- Dengesiz veri setlerinde kritik!

### 5.2 Feature Scaling

**Problem:** Farklı ölçeklerdeki özellikler modeli yanıltabilir.

```python
# Temperature: 1000-40000
# Radius: 0.1-1000

# Model Temperature'a daha fazla ağırlık verebilir (büyük değerler)

# Çözüm: StandardScaler (mean=0, std=1)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Artık tüm özellikler -3 ile 3 arası (yaklaşık)
```

**fit vs transform:**
- `fit()`: İstatistikleri öğren (mean, std)
- `transform()`: Öğrenilen istatistiklerle dönüştür
- **Önemli:** Test setinde `fit` YOK, sadece `transform`!

### 5.3 Random Forest

**Kavram:** Birden fazla karar ağacının oyu

```python
from sklearn.ensemble import RandomForestClassifier

# Model oluştur
model = RandomForestClassifier(
    n_estimators=200,  # 200 ağaç
    max_depth=15,  # Maksimum derinlik
    random_state=42
)

# Eğit
model.fit(X_train_scaled, y_train)

# Tahmin
predictions = model.predict(X_test_scaled)

# Accuracy
from sklearn.metrics import accuracy_score
acc = accuracy_score(y_test, predictions)
print(f"Accuracy: {acc:.2%}")  # 100%
```

**Nasıl çalışır?**
1. 200 farklı karar ağacı oluştur
2. Her ağaç bir tahmin yapar
3. Majority voting: En çok oy alan sınıf kazanır

### 5.4 XGBoost (Gradient Boosting)

**Fark:** Sequential learning (ardışık öğrenme)

```python
from xgboost import XGBClassifier

model = XGBClassifier(
    n_estimators=200,
    max_depth=8,
    learning_rate=0.1
)

model.fit(X_train_scaled, y_train)
predictions = model.predict(X_test_scaled)
```

**Random Forest vs XGBoost:**
- RF: Paralel ağaçlar (bağımsız)
- XGB: Sequential ağaçlar (her biri öncekinin hatasını düzeltir)

---

## 6. Ensemble Learning

### 6.1 Stacking

**Kavram:** Modellerin modelini yapmak

```python
from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression

# Base models
estimators = [
    ('rf', RandomForestClassifier(n_estimators=200)),
    ('xgb', XGBClassifier(n_estimators=200))
]

# Meta-learner
meta = LogisticRegression()

# Stacking
stacking = StackingClassifier(
    estimators=estimators,
    final_estimator=meta,
    cv=5
)

stacking.fit(X_train_scaled, y_train)
predictions = stacking.predict(X_test_scaled)
```

**Nasıl çalışır?**
1. Base modeller tahmin yapar
2. Tahminler yeni özellik olur
3. Meta-learner bu özelliklerle final tahmin yapar

---

## 7. Model Değerlendirme

### 7.1 Confusion Matrix

```python
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, predictions)
```

Satırlar: Gerçek, Sütunlar: Tahmin

### 7.2 Classification Report

```python
from sklearn.metrics import classification_report

print(classification_report(y_test, predictions))
```

- **Precision:** Tahmin edilen pozitiflerden kaçı gerçekten pozitif?
- **Recall:** Gerçek pozitiflerin kaçını bulduk?
- **F1-Score:** Precision ve Recall'un harmonik ortalaması

---

## 8. Proje: Adım Adım

Devam edecek... (Part 2'de kodları sıfırdan yazacağız!)
