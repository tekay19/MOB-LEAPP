import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (12, 8)

# Load the dataset
data_path = Path.home() / ".cache/kagglehub/datasets/brsdincer/star-type-classification/versions/1/Stars.csv"
df = pd.read_csv(data_path)

print("=" * 80)
print("YILDIZ SINIFLANDIRMA VERİ SETİ ANALİZİ")
print("=" * 80)
print("\n📊 VERİ SETİ GENEL BİLGİLERİ:")
print(f"   • Toplam Satır Sayısı: {len(df):,}")
print(f"   • Toplam Sütun Sayısı: {df.shape[1]}")
print(f"   • Veri Boyutu: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

print("\n📋 SÜTUNLAR VE VERİ TİPLERİ:")
print(df.dtypes)

print("\n🔍 İLK 5 KAYIT:")
print(df.head())

print("\n📈 İSTATİSTİKSEL ÖZET:")
print(df.describe())

print("\n❓ EKSİK VERİ ANALİZİ:")
missing = df.isnull().sum()
if missing.sum() > 0:
    print(missing[missing > 0])
else:
    print("   ✅ Eksik veri yok!")

print("\n🎯 HEDEF DEĞİŞKEN DAĞILIMI:")
if 'Star type' in df.columns or 'Type' in df.columns or 'class' in df.columns:
    target_col = [col for col in df.columns if 'type' in col.lower() or 'class' in col.lower()][0]
    print(f"   Hedef Değişken: {target_col}")
    print(df[target_col].value_counts().sort_index())
    print(f"\n   📊 Dağılım Yüzdesi:")
    print((df[target_col].value_counts(normalize=True) * 100).round(2).sort_index())

print("\n" + "=" * 80)
print("VERİ GÖRSELLEŞTME BAŞLIYOR...")
print("=" * 80)

# Korelasyon matrisi
print("\n🔗 KORELASYON ANALİZİ:")
numeric_cols = df.select_dtypes(include=[np.number]).columns
if len(numeric_cols) > 0:
    plt.figure(figsize=(14, 10))
    correlation_matrix = df[numeric_cols].corr()
    sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
                square=True, linewidths=1, cbar_kws={"shrink": 0.8})
    plt.title('Özellikler Arası Korelasyon Matrisi', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('/Users/semihtekay/MLOPS/correlation_matrix.png', dpi=300, bbox_inches='tight')
    print("   ✅ Korelasyon matrisi kaydedildi: correlation_matrix.png")
    plt.close()

# Target distribution
if 'target_col' in locals():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Count plot
    df[target_col].value_counts().sort_index().plot(kind='bar', ax=ax1, color='skyblue', edgecolor='black')
    ax1.set_title('Yıldız Sınıfları Dağılımı', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Yıldız Sınıfı', fontsize=12)
    ax1.set_ylabel('Frekans', fontsize=12)
    ax1.grid(axis='y', alpha=0.3)
    
    # Pie chart
    df[target_col].value_counts().plot(kind='pie', ax=ax2, autopct='%1.1f%%', startangle=90)
    ax2.set_title('Yıldız Sınıfları Yüzde Dağılımı', fontsize=14, fontweight='bold')
    ax2.set_ylabel('')
    
    plt.tight_layout()
    plt.savefig('/Users/semihtekay/MLOPS/target_distribution.png', dpi=300, bbox_inches='tight')
    print("   ✅ Hedef değişken dağılımı kaydedildi: target_distribution.png")
    plt.close()

print("\n✨ Analiz tamamlandı! Görselleştirmeler kaydedildi.")
