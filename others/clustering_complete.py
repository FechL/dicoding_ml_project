# ===============================
# 1. Import Library
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.cluster import KMeans
from yellowbrick.cluster import KElbowVisualizer
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import joblib
import warnings
warnings.filterwarnings('ignore')

# ===============================
# 2. Memuat Dataset
# ===============================

# Load data
url = 'https://docs.google.com/spreadsheets/d/e/2PACX-1vTbg5WVW6W3c8SPNUGc3A3AL-AG32TPEQGpdzARfNICMsLFI0LQj0jporhsLCeVhkN5AoRsTkn08AYl/pub?output=csv'
df = pd.read_csv(url)

# Tampilkan 5 baris pertama dengan function head
df.head()

# Tinjau jumlah baris kolom dan jenis data dalam dataset dengan info
df.info()

# Menampilkan statistik deskriptif dataset dengan menjalankan describe
df.describe()

# ===============================
# (Opsional) EDA - Skilled
# ===============================

# Menampilkan korelasi antar fitur (Opsional Skilled 1)
plt.figure(figsize=(14, 10))
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlation_matrix = df[numeric_cols].corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0)
plt.title('Correlation Matrix of Numerical Features')
plt.tight_layout()
plt.show()

# Menampilkan histogram untuk semua kolom numerik (Opsional Skilled 1)
df[numeric_cols].hist(figsize=(16, 12), bins=30, edgecolor='black')
plt.suptitle('Distribution of Numerical Features')
plt.tight_layout()
plt.show()

# ===============================
# (Opsional) EDA - Advanced
# ===============================

# Visualisasi yang lebih informatif (Opsional Advanced 1)
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# Transaction Amount by Type
sns.boxplot(data=df, x='TransactionType', y='TransactionAmount', ax=axes[0, 0])
axes[0, 0].set_title('Transaction Amount by Type')

# Customer Age Distribution by Channel
sns.violinplot(data=df, x='Channel', y='CustomerAge', ax=axes[0, 1])
axes[0, 1].set_title('Customer Age Distribution by Channel')

# Transaction Duration vs Amount
sns.scatterplot(data=df, x='TransactionDuration', y='TransactionAmount', 
                hue='TransactionType', alpha=0.6, ax=axes[1, 0])
axes[1, 0].set_title('Transaction Duration vs Amount')

# Login Attempts Distribution
sns.countplot(data=df, x='LoginAttempts', ax=axes[1, 1])
axes[1, 1].set_title('Login Attempts Distribution')

plt.tight_layout()
plt.show()

# ===============================
# 3. Pembersihan dan Pra Pemrosesan Data
# ===============================

# Mengecek dataset menggunakan isnull().sum()
df.isnull().sum()

# Mengecek dataset menggunakan duplicated().sum()
df.duplicated().sum()

# Simpan kolom untuk referensi
numerical_cols = ['TransactionAmount', 'AccountBalance', 'CustomerAge', 
                  'TransactionDuration', 'LoginAttempts']
categorical_cols = ['TransactionType', 'Location', 'Channel', 'CustomerOccupation']
id_cols = ['TransactionID', 'AccountID', 'DeviceID', 'MerchantID', 'IP Address']

# Melakukan drop pada kolom yang memiliki keterangan id dan IP Address
df = df.drop(columns=id_cols)

# Melakukan feature encoding menggunakan LabelEncoder() untuk fitur kategorikal
encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

df.head()

# Drop kolom tanggal yang tidak diperlukan untuk clustering
df = df.drop(columns=['TransactionDate', 'PreviousTransactionDate'])

# Melakukan feature scaling menggunakan MinMaxScaler() untuk fitur numerik
scaler = MinMaxScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

df.head()

# Last checking gunakan columns.tolist() untuk checking seluruh fitur yang ada
df.columns.tolist()

# ===============================
# (Opsional) Pembersihan - Skilled
# ===============================

# Menangani data yang hilang (bisa menggunakan dropna() atau metode imputasi fillna())
df = df.dropna()
df.isnull().sum()

# Menghapus data duplikat menggunakan drop_duplicates()
df = df.drop_duplicates()
df.duplicated().sum()

# ===============================
# (Opsional) Pembersihan - Advanced
# ===============================

# Melakukan Handling Outlier Data berdasarkan jumlah outlier
def remove_outliers_iqr(df, columns):
    df_clean = df.copy()
    for col in columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df_clean = df_clean[(df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)]
    return df_clean

df = remove_outliers_iqr(df, numerical_cols)
print(f"Shape after outlier removal: {df.shape}")

# Melakukan binning data berdasarkan kondisi rentang nilai pada fitur numerik
df['TransactionAmount_binned'] = pd.cut(df['TransactionAmount'], 
                                        bins=[0, 0.33, 0.66, 1.0], 
                                        labels=['Low', 'Medium', 'High'])
df['CustomerAge_binned'] = pd.cut(df['CustomerAge'], 
                                  bins=[0, 0.33, 0.66, 1.0], 
                                  labels=['Young', 'Middle', 'Senior'])

le_amount = LabelEncoder()
le_age = LabelEncoder()
df['TransactionAmount_binned'] = le_amount.fit_transform(df['TransactionAmount_binned'])
df['CustomerAge_binned'] = le_age.fit_transform(df['CustomerAge_binned'])

df.head()

# ===============================
# 4. Membangun Model Clustering
# ===============================

# Gunakan describe untuk memastikan proses clustering menggunakan dataset hasil preprocessing
df.describe()

# Melakukan visualisasi Elbow Method menggunakan KElbowVisualizer()
model_elbow = KMeans()
visualizer = KElbowVisualizer(model_elbow, k=(2, 10))
visualizer.fit(df)
visualizer.show()

# Menggunakan algoritma K-Means Clustering
optimal_k = 3  # Sesuaikan dengan hasil elbow method
model_kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
df['cluster'] = model_kmeans.fit_predict(df)

print(f"Clustering completed with {optimal_k} clusters")
print(f"Cluster distribution:\n{df['cluster'].value_counts()}")

# Menyimpan model menggunakan joblib
joblib.dump(model_kmeans, "model_clustering.h5")

# ===============================
# (Opsional) Model Clustering - Skilled
# ===============================

# Menghitung dan menampilkan nilai Silhouette Score
silhouette_avg = silhouette_score(df.drop('cluster', axis=1), df['cluster'])
print(f'Silhouette Score: {silhouette_avg:.4f}')

# Membuat visualisasi hasil clustering
from sklearn.decomposition import PCA as PCA_viz
pca_viz = PCA_viz(n_components=2)
df_pca_viz = pca_viz.fit_transform(df.drop('cluster', axis=1))

plt.figure(figsize=(10, 7))
scatter = plt.scatter(df_pca_viz[:, 0], df_pca_viz[:, 1], 
                     c=df['cluster'], cmap='viridis', alpha=0.6, edgecolors='w')
plt.colorbar(scatter, label='Cluster')
plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.title('K-Means Clustering Visualization (PCA)')
plt.show()

# ===============================
# (Opsional) Model Clustering - Advanced
# ===============================

# Membangun model menggunakan PCA
pca = PCA(n_components=5)
df_pca = pca.fit_transform(df.drop('cluster', axis=1))
data_final = pd.DataFrame(df_pca, columns=['PCA1', 'PCA2', 'PCA3', 'PCA4', 'PCA5'])

model_kmeans_pca = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
model_kmeans_pca.fit(data_final)
data_final['cluster_pca'] = model_kmeans_pca.predict(data_final)

print(f"PCA Clustering completed")
print(f"Explained variance ratio: {pca.explained_variance_ratio_}")
print(f"Total variance explained: {sum(pca.explained_variance_ratio_):.4f}")

# Simpan model PCA sebagai perbandingan
joblib.dump(model_kmeans_pca, "PCA_model_clustering.h5")

# ===============================
# 5. Interpretasi Cluster
# ===============================

# Menampilkan analisis deskriptif minimal mean, min dan max untuk fitur numerik
cluster_analysis = df.groupby('cluster')[numerical_cols].agg(['mean', 'min', 'max'])
cluster_analysis

# ===============================
# 6. Mengeksport Data
# ===============================

# Pastikan nama kolom clustering sudah diubah menjadi Target
df['Target'] = df['cluster']
df = df.drop('cluster', axis=1)

df.head()

# Simpan Data
df.to_csv('data_clustering.csv', index=False)

# ===============================
# (Opsional) Interpretasi - Skilled
# ===============================

# inverse dataset ke rentang normal untuk numerikal
df[numerical_cols] = scaler.inverse_transform(df[numerical_cols])
df.head()

# inverse dataset yang sudah diencode ke kategori aslinya
for col in categorical_cols:
    le = encoders[col]
    df[col] = le.inverse_transform(df[col].astype(int))

df.head()

# Lakukan analisis deskriptif setelah inverse
cluster_analysis_inverse = df.groupby('Target')[numerical_cols].agg(['mean', 'min', 'max'])
cluster_analysis_inverse

# ===============================
# (Opsional) Interpretasi - Advanced
# ===============================

# Mengintegrasikan kembali data yang telah di-inverse dengan hasil cluster
df_final_inverse = df.copy()
df_final_inverse.head()

# Simpan Data
df_final_inverse.to_csv('data_clustering_inverse.csv', index=False)

print("All tasks completed successfully!")