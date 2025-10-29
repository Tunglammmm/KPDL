import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from collections import Counter
import os
import preprocessing
import utils
from collections import defaultdict

# ==========================================================
# 🔹 CHUYỂN DỮ LIỆU VỀ DẠNG ONE-HOT ENCODING
# ==========================================================
def to_onehot_dataframe(transactions):
    """
    Chuyển danh sách giao dịch (list of list) thành DataFrame one-hot
    (kiểu bool để tránh cảnh báo DeprecationWarning)
    """
    all_items = sorted(set(item for trans in transactions for item in trans))
    df_encoded = pd.DataFrame(False, index=range(len(transactions)), columns=all_items)
    for i, trans in enumerate(transactions):
        df_encoded.loc[i, trans] = True
    return df_encoded


# ==========================================================
# 🔹 CHẠY THUẬT TOÁN APRIORI (mlxtend)
# ==========================================================
def run_apriori_fast(transactions, min_support=0.035, min_confidence=0.7, output_path="results/results_apriori_vi.csv"):
    """
    Thực hiện thuật toán Apriori bằng mlxtend (chạy nhanh, tối ưu)
    """
    print("🚀 Đang chạy Apriori (mlxtend)...")

    # Chuyển sang dạng one-hot
    df_onehot = to_onehot_dataframe(transactions)

    # Tìm các tập phổ biến
    frequent_itemsets = apriori(df_onehot, min_support=min_support, use_colnames=True)

    # Sinh luật kết hợp
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)

    # Tính Lift nếu chưa có
    if 'lift' not in rules.columns:
        rules['lift'] = rules['confidence'] / rules['consequent_support']

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    rules.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"✅ Đã tìm được {len(rules)} luật. Kết quả lưu tại: {output_path}")

    # Hiển thị top 5 luật mạnh nhất
    print("\n📋 Top 5 luật mạnh nhất (theo lift):")
    top_rules = rules.sort_values(by="lift", ascending=False).head(5)
    print(top_rules[["antecedents", "consequents", "support", "confidence", "lift"]])
    
    # 🔹 Vẽ biểu đồ
    utils.plot_top_rules(rules, metric="lift", top_n=10, title="Top 10 luật mạnh nhất (Apriori)", output_path="results/plots/apriori_top10.png")
    utils.plot_lift_distribution(rules, output_path="results/plots/apriori_lift_dist.png")


    return rules


# ==========================================================
# 🔹 NHÓM CỤM TỪ THÀNH CHỦ ĐỀ TIỀM ẨN
# ==========================================================
def group_topics_from_rules(csv_path, lift_threshold=5.0):
    """
    Gom các từ xuất hiện cùng nhau trong các luật có Lift > ngưỡng
    => tạo thành các chủ đề tiềm ẩn (topics)
    """
    print("\n📘 Đang nhóm các cụm từ thành chủ đề tiềm ẩn...")

    rules = pd.read_csv(csv_path)
    strong_rules = rules[rules['lift'] > lift_threshold]
    print(f"✅ Giữ lại {len(strong_rules)} luật có Lift > {lift_threshold}")

    topic_graph = defaultdict(set)
    for _, row in strong_rules.iterrows():
        A = [x.strip() for x in str(row['antecedents']).replace("frozenset({", "").replace("})", "").replace("'", "").split(",") if x.strip()]
        B = [x.strip() for x in str(row['consequents']).replace("frozenset({", "").replace("})", "").replace("'", "").split(",") if x.strip()]
        merged = set(A + B)
        for word in merged:
            topic_graph[word].update(merged)

    topics, visited = [], set()
    for word in topic_graph:
        if word not in visited:
            stack, group = [word], set()
            while stack:
                w = stack.pop()
                if w not in visited:
                    visited.add(w)
                    group.add(w)
                    stack.extend(topic_graph[w] - visited)
            topics.append(group)

    print("\n===== 📚 CÁC CHỦ ĐỀ TIỀM ẨN =====")
    for i, t in enumerate(sorted(topics, key=lambda x: -len(x)), 1):
        print(f"Chủ đề {i}: {', '.join(sorted(t))}")

    # Lưu kết quả
    topic_data = [", ".join(sorted(list(t))) for t in topics]
    os.makedirs("results", exist_ok=True)
    pd.DataFrame({'topic_words': topic_data}).to_csv("results/topics_apriori_vi.csv", index=False, encoding='utf-8-sig')
    print("\n✅ Đã lưu các chủ đề vào: results/topics_apriori_vi.csv")


# ==========================================================
# 🔹 CHẠY TRỰC TIẾP
# ==========================================================
if __name__ == "__main__":
    # 1️⃣ Tiền xử lý dữ liệu
    df = preprocessing.load_dataset("data/news_dataset.csv")
    transactions = preprocessing.to_transactions(df)

    # 2️⃣ Lọc từ hiếm để tăng tốc
    def filter_rare_words(transactions, min_freq=3):
        counter = Counter()
        for t in transactions:
            counter.update(t)
        return [[w for w in t if counter[w] >= min_freq] for t in transactions]

    transactions = filter_rare_words(transactions, min_freq=3)

    # 3️⃣ Giới hạn dữ liệu test nhanh
    transactions = transactions[:2000]

    # 4️⃣ Chạy Apriori
    output_path = "results/results_apriori_vi.csv"
    run_apriori_fast(transactions, min_support=0.035, min_confidence=0.7, output_path=output_path)
    

    # 5️⃣ Nhóm cụm từ thành chủ đề tiềm ẩn
    group_topics_from_rules(output_path, lift_threshold=5.0)
