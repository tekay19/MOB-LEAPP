# 🎯 ML Tutorial - Part 2: Pratik Alıştırmalar
## Her Konuyu Kodlayarak Öğren

---

## Alıştırma 1: Veri Yükleme ve Keşif

**Görev:** Veri setini yükle ve temel analiz yap

```python
# ADIM 1: Kütüphaneleri içe aktar
import pandas as pd
import numpy as np

# ADIM 2: Veriyi yükle
df = pd.read_csv('path_to_Stars.csv')

# ADIM 3: İlk alıştırmalar
# TODO: İlk 10 satırı görüntüle


# TODO: Veri setinin boyutunu yazdır (satır, sütun)


# TODO: Her sütunun veri tipini ve eksik veri sayısını göster


# TODO: Temperature sütununun ortalama, min, max değerlerini bul

```

**Çözüm:**
```python
# İlk 10 satır
print(df.head(10))

# Boyut
print(f"Boyut: {df.shape}")  # (240, 7)

# Veri tipleri ve eksik veri
print(df.info())

# İstatistikler
print(f"Ortalama: {df['Temperature'].mean():.2f}")
print(f"Min: {df['Temperature'].min()}")
print(f"Max: {df['Temperature'].max()}")
```

---

## Alıştırma 2: Feature Engineering

**Görev:** Fizik tabanlı yeni özellik oluştur

```python
# Stefan-Boltzmann yasası: L ∝ R² × T⁴
# Yeni özellik: Beklenen parlaklık oranı

# TODO: Stefan_Boltzmann_Ratio adında yeni sütun oluştur
# Formül: L / (R² × T⁴)


# TODO: Logaritmik Temperature özelliği ekle


# TODO: Temperature × Luminosity etkileşim özelliği


# Kontrol et
print(df[['Temperature', 'L', 'R', 'Stefan_Boltzmann_Ratio']].head())
```

**Çözüm:**
```python
df['Stefan_Boltzmann_Ratio'] = df['L'] / (df['R']**2 * df['Temperature']**4)
df['Log_Temperature'] = np.log10(df['Temperature'])
df['Temp_x_Lum'] = df['Temperature'] * df['L']
```

---

## Alıştırma 3: Train-Test Split

**Görev:** Veriyi train ve test olarak böl

```python
from sklearn.model_selection import train_test_split

# TODO: X ve y'yi ayır
# X: Temperature, L, R, A_M (sayısal özellikler)
# y: Type


# TODO: 80-20 bölme yap (stratified)


# TODO: Boyutları yazdır


```

**Çözüm:**
```python
X = df[['Temperature', 'L', 'R', 'A_M']]
y = df['Type']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"X_train: {X_train.shape}")  # (192, 4)
print(f"X_test: {X_test.shape}")    # (48, 4)
```

---

## Alıştırma 4: Feature Scaling

**Görev:** Özellikleri ölçeklendir

```python
from sklearn.preprocessing import StandardScaler

# TODO: Scaler oluştur


# TODO: Train setini fit_transform ile ölçeklendir


# TODO: Test setini transform ile ölçeklendir (FIT YOK!)


# TODO: Ölçeklendirme öncesi ve sonrası mean/std kontrol


```

**Çözüm:**
```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Öncesi - Train mean:", X_train.mean())
print("Sonrası - Train mean:", X_train_scaled.mean(axis=0))  # ~0
print("Sonrası - Train std:", X_train_scaled.std(axis=0))    # ~1
```

---

## Alıştırma 5: İlk Model - Random Forest

**Görev:** Random Forest modeli eğit ve değerlendir

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# TODO: RandomForestClassifier oluştur (n_estimators=100)


# TODO: Modeli eğit


# TODO: Test seti için tahmin yap


# TODO: Accuracy hesapla


```

**Çözüm:**
```python
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, predictions)

print(f"Accuracy: {accuracy:.2%}")
```

---

## Alıştırma 6: Model Karşılaştırma

**Görev:** Farklı modelleri karşılaştır

```python
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# TODO: 3 farklı model oluştur
models = {
    'Random Forest': None,  # RandomForestClassifier
    'XGBoost': None,  # XGBClassifier
}

# TODO: Her modeli eğit ve accuracy'sini hesapla
results = {}


# TODO: Sonuçları yazdır


```

**Çözüm:**
```python
models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, pred)
    results[name] = acc
    print(f"{name}: {acc:.2%}")
```

---

## Alıştırma 7: Confusion Matrix

**Görev:** Confusion matrix oluştur ve görselleştir

```python
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# TODO: Confusion matrix hesapla


# TODO: Heatmap ile görselleştir


```

**Çözüm:**
```python
cm = confusion_matrix(y_test, predictions)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
```

---

## Alıştırma 8: Feature Importance

**Görev:** En önemli özellikleri bul

```python
# TODO: Random Forest'tan feature importance al


# TODO: Önem sırasına göre sırala ve görselleştir


```

**Çözüm:**
```python
importances = model.feature_importances_
feature_names = X.columns

# DataFrame oluştur
imp_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

# Görselleştir
plt.figure(figsize=(10, 6))
plt.barh(imp_df['feature'], imp_df['importance'])
plt.xlabel('Importance')
plt.title('Feature Importance')
plt.gca().invert_yaxis()
plt.show()
```

---

## Alıştırma 9: Cross-Validation

**Görev:** Cross-validation ile model güvenilirliğini test et

```python
from sklearn.model_selection import cross_val_score

# TODO: 5-fold cross-validation yap


# TODO: Ortalama ve standart sapma yazdır


```

**Çözüm:**
```python
scores = cross_val_score(model, X_train_scaled, y_train, cv=5)

print(f"CV Scores: {scores}")
print(f"Mean: {scores.mean():.2%}")
print(f"Std: {scores.std():.2%}")
```

---

## Alıştırma 10: SMOTE ile Class Balancing

**Görev:** Dengesiz veri setini dengele

```python
from imblearn.over_sampling import SMOTE

# TODO: SMOTE oluştur


# TODO: Train setini resample et


# TODO: Öncesi ve sonrası sınıf dağılımlarını karşılaştır


```

**Çözüm:**
```python
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_train)

print("Öncesi:", y_train.value_counts().sort_index().to_dict())
print("Sonrası:", pd.Series(y_train_resampled).value_counts().sort_index().to_dict())
```

---

## 🎯 Mini Proje: Sıfırdan Model Pipeline

**Hedef:** Tüm adımları birleştirip çalışan bir pipeline oluştur

```python
# 1. Kütüphaneleri import et


# 2. Veriyi yükle


# 3. Feature engineering yap


# 4. X, y ayır


# 5. Train-test split


# 6. Scaling


# 7. SMOTE


# 8. Model eğit


# 9. Tahmin ve değerlendirme


# 10. Sonuçları görselleştir


```

**Tam Çözüm:** `mini_project_solution.py` dosyasına bakın!

---

## 📝 Sonraki Adımlar

1. ✅ Bu alıştırmaları teker teker yap
2. ✅ Her adımı anlayıp not al
3. ✅ Parametrelerle oyna (n_estimators, max_depth, vb.)
4. ✅ Farklı feature'lar dene
5. ✅ Kendi veri setinde uygula!

**Kaynaklar:**
- scikit-learn documentation
- Kaggle notebooks
- YouTube tutorials
