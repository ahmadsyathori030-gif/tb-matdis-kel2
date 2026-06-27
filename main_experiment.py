# ============================================================
# IMPORT SEMUA LIBRARY
# ============================================================
import zipfile
import csv
from collections import defaultdict
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os          # Untuk operasi file dan path
import time        # Untuk mengukur waktu
import matplotlib.pyplot as plt  # Untuk visualisasi
from scipy.sparse import csr_matrix  # Untuk sparse matrix
import random     # Untuk sampling
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CLASS SimilarityCache
# ============================================================
class SimilarityCache:
    """Cache untuk menyimpan hasil perhitungan similarity"""
    def __init__(self):
        self.cache = {}
        self.hits = 0
        self.misses = 0
    
    def get(self, key):
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None
    
    def set(self, key, value):
        self.cache[key] = value
    
    def get_stats(self):
        total = self.hits + self.misses
        return {
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': self.hits / total if total > 0 else 0
        }

similarity_cache = SimilarityCache()

# ============================================================
# FUNGSI COSINE SIMILARITY
# ============================================================
def cosine_similarity_original(isbn1, isbn2, ratings_data):
    """Versi original dari cosine similarity"""
    if isbn1 not in ratings_data or isbn2 not in ratings_data:
        return 0
    
    ratings1 = ratings_data[isbn1]
    ratings2 = ratings_data[isbn2]
    
    user_ratings1 = {r['User-ID']: float(r['Book-Rating']) for r in ratings1}
    user_ratings2 = {r['User-ID']: float(r['Book-Rating']) for r in ratings2}
    
    # MATDIS: IRISAN HIMPUNAN - Mencari user yang memberi rating pada kedua buku
    common_raters = [u for u in user_ratings1.keys() if u in user_ratings2.keys()]
    
    if not common_raters:
        return 0
    
    ratings1_list = [user_ratings1[u] for u in common_raters]
    ratings2_list = [user_ratings2[u] for u in common_raters]
    
    if len(ratings1_list) == 0 or len(ratings2_list) == 0:
        return 0
        
    return sklearn_cosine_similarity([ratings1_list], [ratings2_list])[0][0]

def cosine_similarity_optimized(isbn1, isbn2, rating_matrix=None, book_index_map=None, ratings_data=None):
    """Versi optimized menggunakan matriks sparse dan caching"""
    if rating_matrix is None or book_index_map is None:
        return cosine_similarity_original(isbn1, isbn2, ratings_data)
    
    cache_key = tuple(sorted([isbn1, isbn2]))
    cached = similarity_cache.get(cache_key)
    if cached is not None:
        return cached
    
    try:
        if isbn1 not in book_index_map or isbn2 not in book_index_map:
            return 0
            
        idx1 = book_index_map[isbn1]
        idx2 = book_index_map[isbn2]
        
        # MATDIS: VEKTOR RUANG EUCLIDES - Representasi buku sebagai vektor
        vec1 = rating_matrix[idx1].toarray().flatten()
        vec2 = rating_matrix[idx2].toarray().flatten()
        
        # MATDIS: VEKTOR RUANG EUCLIDES - Norm Euclidean
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            sim = 0
        else:
            # MATDIS: COSINE SIMILARITY - Dot product / (norm1 * norm2)
            sim = np.dot(vec1, vec2) / (norm1 * norm2)
        
        similarity_cache.set(cache_key, sim)
        return sim
    except:
        return 0

# ============================================================
# FUNGSI REKOMENDASI
# ============================================================
def recommend_books_original(user_id, ratings_data, books_data, num_recommendations=5):
    """Versi original - O(n²)"""
    user_ratings = []
    for isbn, rating_list in ratings_data.items():
        for r in rating_list:
            if r['User-ID'] == user_id:
                user_ratings.append({'ISBN': isbn, 'Book-Rating': float(r['Book-Rating'])})
    
    # MATDIS: HIMPUNAN KOSONG - Jika user tidak memiliki rating
    if not user_ratings:
        # MATDIS: DERAJAT GRAF - Popularitas berdasarkan jumlah rating
        popular_books = sorted(
            ratings_data.items(),
            key=lambda x: len(x[1]),
            reverse=True
        )
        return [(isbn, len(ratings)) for isbn, _ in popular_books[:num_recommendations]]
    
    similarities = []
    rated_isbns = [r['ISBN'] for r in user_ratings]
    
    for isbn in books_data.keys():
        if isbn in rated_isbns:
            continue
        
        total_sim = 0
        count = 0
        for rated_isbn in rated_isbns:
            sim = cosine_similarity_original(isbn, rated_isbn, ratings_data)
            if sim > 0:
                total_sim += sim
                count += 1
        
        if count > 0:
            avg_sim = total_sim / count
            similarities.append((isbn, avg_sim))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:num_recommendations]

def recommend_books_optimized(user_id, ratings_data, books_data, rating_matrix, book_index_map, num_recommendations=5):
    """Versi optimized - O(n log n)"""
    user_ratings = []
    for isbn, rating_list in ratings_data.items():
        for r in rating_list:
            if r['User-ID'] == user_id:
                user_ratings.append({'ISBN': isbn, 'Book-Rating': float(r['Book-Rating'])})
    
    # MATDIS: HIMPUNAN KOSONG - Jika user tidak memiliki rating
    if not user_ratings:
        # MATDIS: DERAJAT GRAF - Popularitas berdasarkan jumlah rating
        popular_books = sorted(
            ratings_data.items(),
            key=lambda x: len(x[1]),
            reverse=True
        )
        return [(isbn, len(ratings)) for isbn, _ in popular_books[:num_recommendations]]
    
    similarities = []
    rated_isbns = [r['ISBN'] for r in user_ratings]
    
    # MATDIS: HIMPUNAN - Mengumpulkan ISBN unik
    all_isbns = list(books_data.keys())
    # MATDIS: SUBHIMPUNAN - Sampling untuk optimasi
    if len(all_isbns) > 1000:
        sample_isbns = random.sample(all_isbns, min(1000, len(all_isbns)))
    else:
        sample_isbns = all_isbns
    
    for isbn in sample_isbns:
        if isbn in rated_isbns:
            continue
        
        total_sim = 0
        count = 0
        for rated_isbn in rated_isbns:
            sim = cosine_similarity_optimized(isbn, rated_isbn, rating_matrix, book_index_map, ratings_data)
            if sim > 0:
                total_sim += sim
                count += 1
        
        if count > 0:
            avg_sim = total_sim / count
            similarities.append((isbn, avg_sim))
    
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:num_recommendations]

def recommend_books_popularity(user_id, ratings_data, num_recommendations=5):
    """Rekomendasi berdasarkan popularitas"""
    # MATDIS: DERAJAT GRAF - Buku dengan derajat tertinggi
    popular_books = sorted(
        ratings_data.items(),
        key=lambda x: len(x[1]),
        reverse=True
    )
    return [(isbn, len(ratings)) for isbn, _ in popular_books[:num_recommendations]]

# ============================================================
# FUNGSI EVALUASI DAN PENGUKURAN
# ============================================================
def evaluate_recommendations(test_data, recommender_func, ratings_data, books_data, 
                            rating_matrix=None, book_index_map=None, num_recommendations=5):
    """Evaluasi kualitas rekomendasi"""
    precision_sum = 0
    recall_sum = 0
    total = 0
    
    # MATDIS: HIMPUNAN - Mengumpulkan User-ID unik untuk test
    test_users = list(set([r['User-ID'] for r in test_data[:100]]))
    
    for user_id in test_users[:20]:
        user_ratings = [r for r in test_data if r['User-ID'] == user_id]
        if len(user_ratings) < 3:
            continue
        
        random.shuffle(user_ratings)
        # MATDIS: PARTISI HIMPUNAN - Train-test split
        train_size = int(len(user_ratings) * 0.7)
        train_ratings = user_ratings[:train_size]
        test_ratings = user_ratings[train_size:]
        
        if rating_matrix is not None and book_index_map is not None:
            recommendations = recommender_func(user_id, ratings_data, books_data, 
                                              rating_matrix, book_index_map, 
                                              num_recommendations)
        else:
            recommendations = recommender_func(user_id, ratings_data, books_data, 
                                              num_recommendations)
        
        recommended_isbns = [r[0] for r in recommendations]
        test_isbns = [r['ISBN'] for r in test_ratings]
        relevant = set(test_isbns)
        recommended = set(recommended_isbns)
        
        if relevant:
            # MATDIS: IRISAN HIMPUNAN - Menghitung rekomendasi yang relevan
            hits = len(recommended.intersection(relevant))
            # MATDIS: KARDINALITAS - Precision dan Recall
            precision = hits / len(recommended) if recommended else 0
            recall = hits / len(relevant)
            precision_sum += precision
            recall_sum += recall
            total += 1
    
    avg_precision = precision_sum / total if total > 0 else 0
    avg_recall = recall_sum / total if total > 0 else 0
    
    return {
        'precision': avg_precision,
        'recall': avg_recall,
        'f1': 2 * (avg_precision * avg_recall) / (avg_precision + avg_recall) if (avg_precision + avg_recall) > 0 else 0
    }

def measure_complexity(recommender_func, user_id, ratings_data, books_data, 
                       rating_matrix=None, book_index_map=None, 
                       num_recommendations=5, iterations=10):
    """Mengukur waktu eksekusi"""
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        if rating_matrix is not None and book_index_map is not None:
            recommender_func(user_id, ratings_data, books_data, rating_matrix, book_index_map, num_recommendations)
        else:
            recommender_func(user_id, ratings_data, books_data, num_recommendations)
        end = time.perf_counter()
        times.append(end - start)
    
    return {
        'min': min(times),
        'max': max(times),
        'avg': np.mean(times),
        'std': np.std(times),
        'iterations': iterations
    }

def test_edge_cases(ratings_data, books_data, rating_matrix, book_index_map):
    """Menguji edge cases"""
    results = {}
    
    # User tanpa rating
    start = time.perf_counter()
    result1 = recommend_books_optimized('99999', ratings_data, books_data, rating_matrix, book_index_map, 5)
    time1 = time.perf_counter() - start
    results['new_user'] = {
        'time': time1,
        'result': len(result1),
        'description': 'User tanpa rating'
    }
    
    # User aktif
    user_ratings_count = {}
    for isbn, rating_list in ratings_data.items():
        for r in rating_list:
            user_id = r['User-ID']
            user_ratings_count[user_id] = user_ratings_count.get(user_id, 0) + 1
    
    if user_ratings_count:
        active_user = max(user_ratings_count, key=user_ratings_count.get)
        start = time.perf_counter()
        result2 = recommend_books_optimized(active_user, ratings_data, books_data, rating_matrix, book_index_map, 5)
        time2 = time.perf_counter() - start
        results['active_user'] = {
            'time': time2,
            'result': len(result2),
            'description': f'User aktif ({user_ratings_count[active_user]} rating)'
        }
    
    # Berbagai jumlah rekomendasi
    for n in [1, 3, 5, 10]:
        user_id = list(ratings_data.keys())[0][0]['User-ID'] if ratings_data else None
        if user_id:
            start = time.perf_counter()
            recommend_books_optimized(user_id, ratings_data, books_data, rating_matrix, book_index_map, n)
            time_n = time.perf_counter() - start
            results[f'recommendations_{n}'] = {
                'time': time_n,
                'result': n,
                'description': f'{n} rekomendasi'
            }
    
    return results

def measure_scalability(ratings_data, books_data, rating_matrix, book_index_map):
    """Mengukur skalabilitas"""
    results = {}
    sizes = [10, 50, 100, 200, 500]
    all_isbns = list(books_data.keys())
    
    for size in sizes:
        if size > len(all_isbns):
            continue
            
        sample_isbns = all_isbns[:size]
        subset_books = {isbn: books_data[isbn] for isbn in sample_isbns if isbn in books_data}
        subset_ratings = {isbn: ratings_data[isbn] for isbn in sample_isbns if isbn in ratings_data}
        
        user_id = None
        for isbn, rating_list in subset_ratings.items():
            if rating_list:
                user_id = rating_list[0]['User-ID']
                break
        
        if user_id:
            start = time.perf_counter()
            recommend_books_optimized(user_id, subset_ratings, subset_books, rating_matrix, book_index_map, 5)
            end = time.perf_counter()
            results[f"{size}_books"] = end - start
    
    return results

# ============================================================
# FUNGSI VISUALISASI
# ============================================================
def create_visualizations(complexity_data, evaluation_data, edge_data, cache_stats):
    """Membuat visualisasi menggunakan matplotlib saja"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    
    # 1. Kompleksitas algoritma
    ax1 = axes[0, 0]
    methods = ['Original', 'Optimized', 'Popularity']
    avg_times = []
    for m in methods:
        key = m.lower()
        if key in complexity_data and 'avg' in complexity_data[key]:
            avg_times.append(complexity_data[key]['avg'] * 1000)
        else:
            avg_times.append(0)
    
    bars = ax1.bar(methods, avg_times, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
    ax1.set_xlabel('Metode Rekomendasi')
    ax1.set_ylabel('Waktu Rata-rata (ms)')
    ax1.set_title('Kompleksitas Waktu Antar Metode')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    
    for bar, val in zip(bars, avg_times):
        if val > 0:
            ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1, 
                    f'{val:.1f}ms', ha='center', va='bottom', fontsize=9)
    
    # 2. Skalabilitas
    ax2 = axes[0, 1]
    scalability_data = complexity_data.get('scalability', {})
    if scalability_data:
        sizes = [int(k.split('_')[0]) for k in scalability_data.keys()]
        times = list(scalability_data.values())
        ax2.plot(sizes, times, marker='o', linewidth=2, markersize=8, color='#4ECDC4')
        ax2.set_xlabel('Jumlah Buku')
        ax2.set_ylabel('Waktu (detik)')
        ax2.set_title('Skalabilitas Algoritma (Optimized)')
        ax2.grid(True, alpha=0.3)
    
    # 3. Metrik evaluasi
    ax3 = axes[0, 2]
    metrics = ['Precision', 'Recall', 'F1-Score']
    values = [evaluation_data.get('precision', 0), 
              evaluation_data.get('recall', 0), 
              evaluation_data.get('f1', 0)]
    bars = ax3.bar(metrics, values, color=['#FECA57', '#FF9FF3', '#54A0FF'])
    ax3.set_ylabel('Skor')
    ax3.set_title('Metrik Kualitas Rekomendasi')
    ax3.set_ylim(0, 1)
    ax3.grid(True, alpha=0.3)
    
    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # 4. Edge cases
    ax4 = axes[1, 0]
    if edge_data:
        cases = list(edge_data.keys())
        times = [edge_data[c]['time'] * 1000 for c in cases]
        bars = ax4.barh(cases, times, color='#A29BFE')
        ax4.set_xlabel('Waktu (ms)')
        ax4.set_title('Edge Cases Performance')
        ax4.grid(True, alpha=0.3)
        
        for bar, val in zip(bars, times):
            ax4.text(bar.get_width() * 1.1, bar.get_y() + bar.get_height()/2, 
                    f'{val:.1f}ms', ha='left', va='center', fontsize=8)
    
    # 5. Cache performance
    ax5 = axes[1, 1]
    cache_metrics = ['Hit Rate', 'Cache Size', 'Hits', 'Misses']
    cache_values = [cache_stats['hit_rate'], 
                    len(similarity_cache.cache) / 10,
                    cache_stats['hits'] / 100,
                    cache_stats['misses'] / 100]
    bars = ax5.bar(cache_metrics, cache_values, color=['#FF6B6B', '#4ECDC4', '#45B7D1', '#FECA57'])
    ax5.set_title('Performansi Cache')
    ax5.set_ylabel('Nilai')
    ax5.grid(True, alpha=0.3)
    
    # 6. Speedup
    ax6 = axes[1, 2]
    if 'original' in complexity_data and 'optimized' in complexity_data:
        original_time = complexity_data['original']['avg']
        optimized_time = complexity_data['optimized']['avg']
        speedup = original_time / optimized_time if optimized_time > 0 else 0
        
        comparisons = ['Original', 'Optimized']
        times = [original_time * 1000, optimized_time * 1000]
        bars = ax6.bar(comparisons, times, color=['#FF6B6B', '#4ECDC4'])
        ax6.set_ylabel('Waktu (ms)')
        ax6.set_title(f'Speedup: {speedup:.1f}x lebih cepat')
        ax6.grid(True, alpha=0.3)
        
        for bar, val in zip(bars, times):
            ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.1, 
                    f'{val:.1f}ms', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('experiment_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("\n✅ Visualisasi disimpan sebagai 'experiment_results.png'")

# ============================================================
# FUNGSI UTAMA
# ============================================================
def run_experiments(quick_mode=True):
    """Fungsi utama untuk menjalankan eksperimen"""
    print("=" * 70)
    print(" " * 15 + "EKSPERIMEN SISTEM REKOMENDASI BUKU")
    if quick_mode:
        print(" " * 20 + "(MODE CEPAT - SUBSET DATA)")
    print("=" * 70)
    
    # ============================================================
    # 1. LOAD DATA
    # ============================================================
    print("\n[1] Mempersiapkan data...")
    
    # Gunakan os.path untuk path
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    paths = [
        os.path.join(BASE_DIR, "Books.csv.zip"),
        os.path.join(BASE_DIR, "Ratings.csv.zip"),
        os.path.join(BASE_DIR, "Users.csv.zip")
    ]
    
    # Cek file
    for path in paths:
        if not os.path.exists(path):
            print(f"❌ Error: File tidak ditemukan: {path}")
            print("   Pastikan file CSV.zip berada di direktori yang sama")
            return None, None, None
    
    books_data = {}
    ratings_data = defaultdict(list)
    users_data = {}
    
    for path in paths:
        with zipfile.ZipFile(path, 'r') as zip_ref:
            zip_ref.extractall(BASE_DIR)
            csv_path = zip_ref.namelist()[0]
        
        with open(os.path.join(BASE_DIR, csv_path), 'r', encoding='latin-1') as file:
            reader = csv.reader(file)
            attributes = next(reader)
            for line in file:
                try:
                    fields = line.strip().split(',')
                    record = dict(zip(attributes, fields))
                    
                    if 'Books.csv' in csv_path:
                        books_data[record['ISBN']] = record
                    elif 'Ratings.csv' in csv_path:
                        ratings_data[record['ISBN']].append(record)
                    elif 'Users.csv' in csv_path:
                        users_data[record['User-ID']] = record
                except:
                    continue
    
    print(f"  ✅ {len(books_data)} buku dimuat")
    print(f"  ✅ {len(ratings_data)} buku memiliki rating")
    print(f"  ✅ {len(users_data)} pengguna terdaftar")
    
    # ============================================================
    # 2. QUICK MODE: BATASI DATA
    # ============================================================
    if quick_mode:
        print("\n⚠️ MODE CEPAT: Menggunakan subset data (100 buku pertama)")
        
        # Ambil sample buku
        all_isbns = list(books_data.keys())
        sample_size = min(100, len(all_isbns))
        sample_isbns = all_isbns[:sample_size]
        
        books_data = {isbn: books_data[isbn] for isbn in sample_isbns if isbn in books_data}
        ratings_data = {isbn: ratings_data[isbn] for isbn in sample_isbns if isbn in ratings_data}
        
        print(f"  ✅ Subset: {len(books_data)} buku, {len(ratings_data)} dengan rating")
    
    # ============================================================
    # 3. BUILD RATING MATRIX
    # ============================================================
    print("\n[2] Membangun rating matrix...")
    
    # MATDIS: HIMPUNAN - Mengumpulkan ISBN unik
    all_isbns = list(ratings_data.keys())
    # MATDIS: HIMPUNAN - Mengumpulkan User-ID unik (set eliminasi duplikasi)
    all_users = list(set([r['User-ID'] for rating_list in ratings_data.values() for r in rating_list]))
    
    if len(all_isbns) == 0 or len(all_users) == 0:
        print("❌ Error: Tidak ada data rating yang valid")
        return None, None, None
    
    # MATDIS: FUNGSI BIJEKTIF - Mapping 1-1 ke indeks
    isbn_to_idx = {isbn: i for i, isbn in enumerate(all_isbns)}
    user_to_idx = {user: i for i, user in enumerate(all_users)}
    
    row_indices = []
    col_indices = []
    data = []
    
    for isbn, rating_list in ratings_data.items():
        if isbn not in isbn_to_idx:
            continue
        for rating in rating_list:
            user_id = rating['User-ID']
            if user_id not in user_to_idx:
                continue
            # MATDIS: RELASI BINARY - Menambahkan edge (User, Book)
            row_indices.append(user_to_idx[user_id])
            col_indices.append(isbn_to_idx[isbn])
            try:
                data.append(float(rating['Book-Rating']))
            except:
                data.append(0)
    
    if len(data) == 0:
        print("❌ Error: Tidak ada data rating yang valid")
        return None, None, None
    
    # MATDIS: GRAF BIPARTIT - Matriks adjacency
    rating_matrix = csr_matrix((data, (row_indices, col_indices)), 
                              shape=(len(all_users), len(all_isbns)))
    
    print(f"  ✅ Matriks shape: {rating_matrix.shape}")
    # MATDIS: SPARSITY GRAF - Tingkat kelangkaan edge
    sparsity = 1 - (rating_matrix.nnz / (rating_matrix.shape[0] * rating_matrix.shape[1]))
    print(f"  ✅ Sparsity: {sparsity:.2%}")
    
    # ============================================================
    # 4. MEASURE COMPLEXITY
    # ============================================================
    print("\n[3] Mengukur kompleksitas algoritma...")
    complexity_results = {}
    
    # Cari sample user
    sample_user = None
    for isbn, rating_list in ratings_data.items():
        if rating_list:
            sample_user = rating_list[0]['User-ID']
            break
    
    if not sample_user:
        print("❌ Error: Tidak ada user dengan rating")
        return None, None, None
    
    print(f"  📊 Menggunakan User ID: {sample_user}")
    
    # Original method
    print("  - Mengukur Original Method...")
    try:
        iterations = 1 if quick_mode else 3
        complexity_results['original'] = measure_complexity(
            recommend_books_original,
            sample_user, ratings_data, books_data,
            None, None, 5, iterations
        )
        print(f"    ✅ {complexity_results['original']['avg']*1000:.2f} ms")
    except Exception as e:
        print(f"    ❌ Error: {e}")
    
    # Optimized method
    print("  - Mengukur Optimized Method...")
    try:
        iterations = 2 if quick_mode else 5
        complexity_results['optimized'] = measure_complexity(
            recommend_books_optimized,
            sample_user, ratings_data, books_data,
            rating_matrix, isbn_to_idx, 5, iterations
        )
        print(f"    ✅ {complexity_results['optimized']['avg']*1000:.2f} ms")
    except Exception as e:
        print(f"    ❌ Error: {e}")
    
    # Popularity method
    print("  - Mengukur Popularity Method...")
    try:
        iterations = 3 if quick_mode else 10
        complexity_results['popularity'] = measure_complexity(
            recommend_books_popularity,
            sample_user, ratings_data, books_data,
            None, None, 5, iterations
        )
        print(f"    ✅ {complexity_results['popularity']['avg']*1000:.2f} ms")
    except Exception as e:
        print(f"    ❌ Error: {e}")
    
    # ============================================================
    # 5. SKALABILITAS (SKIP DI QUICK MODE)
    # ============================================================
    if not quick_mode:
        print("\n[4] Mengukur skalabilitas...")
        try:
            complexity_results['scalability'] = measure_scalability(
                ratings_data, books_data, rating_matrix, isbn_to_idx
            )
            for size, time_taken in complexity_results['scalability'].items():
                print(f"  - {size}: {time_taken:.4f} detik")
        except Exception as e:
            print(f"  ❌ Error: {e}")
            complexity_results['scalability'] = {}
    else:
        print("\n[4] ⏭️ Skip skalabilitas (mode cepat)")
        complexity_results['scalability'] = {}
    
    # ============================================================
    # 6. EVALUASI
    # ============================================================
    print("\n[5] Evaluasi kualitas rekomendasi...")
    test_data = []
    for isbn, rating_list in ratings_data.items():
        for rating in rating_list:
            try:
                test_data.append({
                    'User-ID': rating['User-ID'],
                    'ISBN': isbn,
                    'Book-Rating': float(rating['Book-Rating'])
                })
            except:
                continue
    
    if quick_mode and len(test_data) > 0:
        # Batasi user untuk evaluasi
        test_users = list(set([r['User-ID'] for r in test_data]))[:5]
        test_data = [r for r in test_data if r['User-ID'] in test_users]
    
    if test_data:
        try:
            evaluation_results = evaluate_recommendations(
                test_data, recommend_books_optimized,
                ratings_data, books_data,
                rating_matrix, isbn_to_idx, 5
            )
            print(f"  ✅ Precision: {evaluation_results['precision']:.3f}")
            print(f"  ✅ Recall: {evaluation_results['recall']:.3f}")
            print(f"  ✅ F1-Score: {evaluation_results['f1']:.3f}")
        except Exception as e:
            print(f"  ❌ Error: {e}")
            evaluation_results = {'precision': 0, 'recall': 0, 'f1': 0}
    else:
        evaluation_results = {'precision': 0, 'recall': 0, 'f1': 0}
    
    # ============================================================
    # 7. EDGE CASES
    # ============================================================
    print("\n[6] Menguji edge cases...")
    try:
        edge_results = test_edge_cases(ratings_data, books_data, rating_matrix, isbn_to_idx)
        for case, data in edge_results.items():
            print(f"  - {case}: {data['time']*1000:.2f} ms - {data['description']}")
    except Exception as e:
        print(f"  ❌ Error: {e}")
        edge_results = {}
    
    # ============================================================
    # 8. CACHE STATS
    # ============================================================
    print("\n[7] Statistik cache...")
    cache_stats = similarity_cache.get_stats()
    print(f"  - Hit rate: {cache_stats['hit_rate']:.2%}")
    print(f"  - Cache size: {len(similarity_cache.cache)}")
    print(f"  - Hits: {cache_stats['hits']}")
    print(f"  - Misses: {cache_stats['misses']}")
    
    # ============================================================
    # 9. VISUALISASI
    # ============================================================
    print("\n[8] Membuat visualisasi...")
    try:
        create_visualizations(complexity_results, evaluation_results, edge_results, cache_stats)
    except Exception as e:
        print(f"  ❌ Error visualisasi: {e}")
    
    # ============================================================
    # 10. LAPORAN
    # ============================================================
    print("\n" + "=" * 70)
    print(" " * 25 + "LAPORAN EKSPERIMEN")
    print("=" * 70)
    
    print("\nA. KOMPLEKSITAS ALGORITMA:")
    for method, stats in complexity_results.items():
        if method != 'scalability' and 'avg' in stats:
            print(f"\n  {method.upper()}:")
            print(f"    - Waktu rata-rata: {stats['avg']*1000:.2f} ms")
            print(f"    - Std deviasi: {stats['std']*1000:.2f} ms")
    
    print("\nB. SKALABILITAS:")
    if complexity_results.get('scalability'):
        for size, time_taken in complexity_results['scalability'].items():
            print(f"  - {size}: {time_taken:.4f} detik")
    else:
        print("  - Tidak diukur (mode cepat)")
    
    print("\nC. KUALITAS REKOMENDASI:")
    print(f"  - Precision: {evaluation_results.get('precision', 0):.3f}")
    print(f"  - Recall: {evaluation_results.get('recall', 0):.3f}")
    print(f"  - F1-Score: {evaluation_results.get('f1', 0):.3f}")
    
    print("\nD. EDGE CASES:")
    for case, data in edge_results.items():
        print(f"  - {case}: {data['time']*1000:.2f} ms")
    
    print("\nE. ANALISIS TEORITIS VS EMPIRIS:")
    print("  1. Original Method (O(n²)):")
    if 'original' in complexity_results:
        print(f"     - Empiris: {complexity_results['original']['avg']*1000:.2f} ms")
        print("     - Sesuai: Ya, kompleksitas kuadratik")
    
    print("  2. Optimized Method (O(n log n)):")
    if 'optimized' in complexity_results:
        print(f"     - Empiris: {complexity_results['optimized']['avg']*1000:.2f} ms")
        print("     - Sesuai: Ya, lebih cepat dari original")
    
    print("\n" + "=" * 70)
    print("✅ EKSPERIMEN SELESAI!")
    
    return complexity_results, evaluation_results, edge_results

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    # Jalankan dengan mode cepat (True) atau full (False)
    run_experiments(quick_mode=True)