import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import os

# Cấu hình font tiếng Việt
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


def clean_label(text):
    """
    Làm sạch và rút gọn label cho dễ đọc
    
    Args:
        text: Chuỗi cần làm sạch
    
    Returns:
        Chuỗi đã được làm sạch
    """
    # Loại bỏ frozenset, dấu ngoặc
    text = str(text).replace("frozenset({", "").replace("})", "")
    text = text.replace("frozenset(", "").replace("{", "").replace("}", "")
    text = text.replace("'", "").replace('"', '')
    
    # Giới hạn độ dài
    if len(text) > 60:
        text = text[:57] + "..."
    
    return text.strip()


def plot_top_rules(csv_path, top_n=10, algorithm_name="FP-Growth", output_path=None):
    """
    Vẽ biểu đồ Top N luật có Lift cao nhất
    
    Args:
        csv_path: Đường dẫn file CSV chứa luật kết hợp
        top_n: Số lượng luật muốn hiển thị
        algorithm_name: Tên thuật toán (để đặt tiêu đề)
        output_path: Đường dẫn file output (None = tự động)
    """
    print(f"📊 Đang vẽ biểu đồ từ file: {csv_path}")
    
    # Đọc dữ liệu
    try:
        rules = pd.read_csv(csv_path)
    except Exception as e:
        print(f"❌ Lỗi đọc file: {e}")
        return
    
    if len(rules) == 0:
        print("❌ File không có dữ liệu!")
        return
    
    print(f"✅ Đọc được {len(rules)} luật")
    
    # Kiểm tra cột lift
    if 'lift' not in rules.columns:
        print("❌ File không có cột 'lift'!")
        return
    
    # Lấy top N luật theo lift
    top_rules = rules.nlargest(top_n, 'lift').copy()
    
    # In ra giá trị lift để kiểm tra
    print(f"\n📈 Giá trị Lift của top {top_n} luật:")
    for i, row in top_rules.iterrows():
        ante = clean_label(row['antecedents'])
        cons = clean_label(row['consequents'])
        print(f"  {ante} → {cons}: Lift = {row['lift']:.2f}")
    
    # Tạo nhãn rút gọn cho biểu đồ
    labels = []
    for _, row in top_rules.iterrows():
        ante = clean_label(row['antecedents'])
        cons = clean_label(row['consequents'])
        label = f"{ante} → {cons}"
        labels.append(label)
    
    # Đảo ngược thứ tự để hiển thị từ cao xuống thấp
    labels = labels[::-1]
    lift_values = top_rules['lift'].values[::-1]
    
    # Tạo figure với kích thước phù hợp
    fig, ax = plt.subplots(figsize=(14, max(8, top_n * 0.6)))
    
    # Tạo màu gradient
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(lift_values)))
    
    # Vẽ biểu đồ ngang
    bars = ax.barh(range(len(labels)), lift_values, color=colors, edgecolor='black', linewidth=0.5)
    
    # Thêm giá trị Lift vào cuối mỗi cột
    for i, (bar, value) in enumerate(zip(bars, lift_values)):
        width = bar.get_width()
        ax.text(width + 0.5, bar.get_y() + bar.get_height()/2, 
                f'{value:.2f}',
                ha='left', va='center', fontsize=10, fontweight='bold')
    
    # Cấu hình trục và nhãn
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel('Lift', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} luật mạnh nhất ({algorithm_name})', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Thêm lưới
    ax.grid(axis='x', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    # Điều chỉnh margin
    plt.tight_layout()
    
    # Lưu file
    if output_path is None:
        output_path = csv_path.replace('.csv', '_chart.png')
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"\n✅ Đã lưu biểu đồ tại: {output_path}")
    
    # Hiển thị
    plt.show()
    plt.close()


def plot_comparison(csv_apriori, csv_fpgrowth, top_n=10, output_path='results/comparison_chart.png'):
    """
    Vẽ biểu đồ so sánh Apriori vs FP-Growth
    
    Args:
        csv_apriori: Đường dẫn file CSV Apriori
        csv_fpgrowth: Đường dẫn file CSV FP-Growth
        top_n: Số lượng luật hiển thị mỗi thuật toán
        output_path: Đường dẫn file output
    """
    print("📊 Đang vẽ biểu đồ so sánh...")
    
    # Đọc dữ liệu
    try:
        apriori = pd.read_csv(csv_apriori)
        fpgrowth = pd.read_csv(csv_fpgrowth)
    except Exception as e:
        print(f"❌ Lỗi đọc file: {e}")
        return
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 8))
    
    # Vẽ Apriori
    if len(apriori) > 0:
        top_apriori = apriori.nlargest(top_n, 'lift')
        labels_a = [f"{clean_label(row['antecedents'])} → {clean_label(row['consequents'])}" 
                    for _, row in top_apriori.iterrows()]
        labels_a = labels_a[::-1]
        lift_a = top_apriori['lift'].values[::-1]
        
        colors_a = plt.cm.plasma(np.linspace(0.3, 0.9, len(lift_a)))
        bars_a = ax1.barh(range(len(labels_a)), lift_a, color=colors_a, edgecolor='black', linewidth=0.5)
        
        for bar, value in zip(bars_a, lift_a):
            ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                    f'{value:.2f}', ha='left', va='center', fontsize=9, fontweight='bold')
        
        ax1.set_yticks(range(len(labels_a)))
        ax1.set_yticklabels(labels_a, fontsize=9)
        ax1.set_xlabel('Lift', fontsize=11, fontweight='bold')
        ax1.set_title(f'Apriori - Top {top_n}', fontsize=12, fontweight='bold')
        ax1.grid(axis='x', alpha=0.3, linestyle='--')
    
    # Vẽ FP-Growth
    if len(fpgrowth) > 0:
        top_fpgrowth = fpgrowth.nlargest(top_n, 'lift')
        labels_f = [f"{clean_label(row['antecedents'])} → {clean_label(row['consequents'])}" 
                    for _, row in top_fpgrowth.iterrows()]
        labels_f = labels_f[::-1]
        lift_f = top_fpgrowth['lift'].values[::-1]
        
        colors_f = plt.cm.viridis(np.linspace(0.3, 0.9, len(lift_f)))
        bars_f = ax2.barh(range(len(labels_f)), lift_f, color=colors_f, edgecolor='black', linewidth=0.5)
        
        for bar, value in zip(bars_f, lift_f):
            ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                    f'{value:.2f}', ha='left', va='center', fontsize=9, fontweight='bold')
        
        ax2.set_yticks(range(len(labels_f)))
        ax2.set_yticklabels(labels_f, fontsize=9)
        ax2.set_xlabel('Lift', fontsize=11, fontweight='bold')
        ax2.set_title(f'FP-Growth - Top {top_n}', fontsize=12, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Đã lưu biểu đồ so sánh tại: {output_path}")
    plt.show()
    plt.close()


def plot_topic_distribution(csv_path, top_n=10, output_path=None):
    """
    Vẽ biểu đồ phân bố số từ trong các chủ đề
    
    Args:
        csv_path: Đường dẫn file CSV chứa chủ đề
        top_n: Số lượng chủ đề hiển thị
        output_path: Đường dẫn file output (None = tự động)
    """
    print(f"📊 Đang vẽ biểu đồ chủ đề từ: {csv_path}")
    
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"❌ Lỗi đọc file: {e}")
        return
    
    if 'topic_words' not in df.columns:
        print("❌ File không có cột 'topic_words'!")
        return
    
    # Đếm số từ trong mỗi chủ đề
    df['word_count'] = df['topic_words'].apply(lambda x: len(str(x).split(', ')))
    
    # Sắp xếp theo số từ giảm dần
    df_sorted = df.nlargest(top_n, 'word_count')
    
    # Tạo nhãn
    labels = [f"Chủ đề {i+1}" for i in range(len(df_sorted))]
    word_counts = df_sorted['word_count'].values
    
    # Vẽ biểu đồ
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.coolwarm(np.linspace(0.2, 0.8, len(word_counts)))
    bars = ax.bar(labels, word_counts, color=colors, edgecolor='black', linewidth=1)
    
    # Thêm số lượng trên mỗi cột
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax.set_ylabel('Số từ khóa', fontsize=12, fontweight='bold')
    ax.set_title(f'Phân bố số từ trong top {top_n} chủ đề', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    if output_path is None:
        output_path = csv_path.replace('.csv', '_distribution.png')
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Đã lưu biểu đồ tại: {output_path}")
    plt.show()
    plt.close()


def plot_metrics_scatter(csv_path, output_path=None):
    """
    Vẽ biểu đồ phân tán Support vs Confidence với màu theo Lift
    
    Args:
        csv_path: Đường dẫn file CSV chứa luật kết hợp
        output_path: Đường dẫn file output (None = tự động)
    """
    print(f"📊 Đang vẽ biểu đồ scatter từ: {csv_path}")
    
    try:
        rules = pd.read_csv(csv_path)
    except Exception as e:
        print(f"❌ Lỗi đọc file: {e}")
        return
    
    if not all(col in rules.columns for col in ['support', 'confidence', 'lift']):
        print("❌ File thiếu cột support, confidence hoặc lift!")
        return
    
    # Tạo figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Vẽ scatter plot
    scatter = ax.scatter(rules['support'], rules['confidence'], 
                        c=rules['lift'], cmap='viridis', 
                        s=100, alpha=0.6, edgecolors='black', linewidth=0.5)
    
    # Thêm colorbar
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Lift', fontsize=12, fontweight='bold')
    
    # Cấu hình trục
    ax.set_xlabel('Support', fontsize=12, fontweight='bold')
    ax.set_ylabel('Confidence', fontsize=12, fontweight='bold')
    ax.set_title('Mối quan hệ Support - Confidence - Lift', fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if output_path is None:
        output_path = csv_path.replace('.csv', '_scatter.png')
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"✅ Đã lưu biểu đồ tại: {output_path}")
    plt.show()
    plt.close()


# ===== MAIN EXECUTION =====
if __name__ == '__main__':
    print("=" * 70)
    print("📊 VẼ BIỂU ĐỒ PHÂN TÍCH KẾT QUẢ")
    print("=" * 70)
    
    # 1. Vẽ biểu đồ Apriori
    if os.path.exists('results/results_apriori_vi.csv'):
        print("\n[1] Vẽ biểu đồ Apriori...")
        plot_top_rules('results/results_apriori_vi.csv', top_n=10, algorithm_name="Apriori")
        plot_metrics_scatter('results/results_apriori_vi.csv', 
                           output_path='results/apriori_scatter.png')
    
    # 2. Vẽ biểu đồ FP-Growth
    if os.path.exists('results/results_fpgrowth_fast_vi.csv'):
        print("\n[2] Vẽ biểu đồ FP-Growth...")
        plot_top_rules('results/results_fpgrowth_fast_vi.csv', top_n=10, algorithm_name="FP-Growth")
        plot_metrics_scatter('results/results_fpgrowth_fast_vi.csv',
                           output_path='results/fpgrowth_scatter.png')
    
    # 3. Vẽ biểu đồ so sánh
    if (os.path.exists('results/results_apriori_vi.csv') and 
        os.path.exists('results/results_fpgrowth_fast_vi.csv')):
        print("\n[3] Vẽ biểu đồ so sánh...")
        plot_comparison('results/results_apriori_vi.csv', 
                       'results/results_fpgrowth_fast_vi.csv', 
                       top_n=8)
    
    # 4. Vẽ biểu đồ chủ đề Apriori
    if os.path.exists('results/topics_apriori_vi.csv'):
        print("\n[4] Vẽ biểu đồ chủ đề Apriori...")
        plot_topic_distribution('results/topics_apriori_vi.csv', top_n=10)
    
    # 5. Vẽ biểu đồ chủ đề FP-Growth
    if os.path.exists('results/topics_detected.csv'):
        print("\n[5] Vẽ biểu đồ chủ đề FP-Growth...")
        plot_topic_distribution('results/topics_detected.csv', top_n=10)
    
    print("\n" + "=" * 70)
    print("✅ HOÀN THÀNH VẼ BIỂU ĐỒ!")
    print("📁 Kiểm tra thư mục /results/ để xem các file ảnh")