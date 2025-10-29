import re
import pandas as pd
from underthesea import word_tokenize
import matplotlib.pyplot as plt
import seaborn as sns
import os
# ===============================
# 🔹 DANH SÁCH STOPWORD TIẾNG VIỆT
# ===============================
VIETNAMESE_STOPWORDS = set([
    "và", "là", "của", "có", "cho", "với", "được", "trong", "khi", "đã", "này", "nên",
    "như", "một", "các", "những", "từ", "rằng", "theo", "vì", "thì", "lại", "ra", "đó",
    "để", "đến", "còn", "rất", "vẫn", "nữa", "vào", "đang", "hay", "cũng", "nếu", "sẽ",
    "trên", "nhiều", "năm", "hơn", "vừa", "này", "nơi", "khiến", "do"
])

# ===============================
# 🔹 HÀM LÀM SẠCH VĂN BẢN
# ===============================
def clean_text(text):
    """
    Làm sạch văn bản tiếng Việt:
    - Bỏ ký tự đặc biệt, dấu câu, số, URL
    - Giữ lại dấu tiếng Việt
    - Chuẩn hóa khoảng trắng
    """
    if not isinstance(text, str):
        text = str(text)
    text = text.lower()

    # Loại bỏ URL và ký tự không phải chữ tiếng Việt
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"[^a-zA-ZÀ-ỹĂăÂâÊêÔôƠơƯưĐđ\s]", " ", text)

    # Chuẩn hóa khoảng trắng
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ===============================
# 🔹 HÀM TÁCH TỪ TIẾNG VIỆT
# ===============================
def tokenize(text):
    """
    Tách text thành danh sách từ tiếng Việt (tokens),
    sử dụng underthesea và loại bỏ stopword cơ bản.
    """
    txt = clean_text(text)

    # Tách từ bằng underthesea
    tokens = word_tokenize(txt)

    # Bỏ từ rỗng và stopword
    tokens = [t.strip() for t in tokens if len(t.strip()) > 0 and t not in VIETNAMESE_STOPWORDS]

    return tokens

# ===============================
# 🔹 VẼ BIỂU ĐỒ LUẬT KẾT HỢP
# ===============================
def plot_top_rules(rules_df, metric="lift", top_n=10, title="Top Luật Kết Hợp", output_path="results/plots/top_rules.png"):
    """
    Vẽ biểu đồ top N luật mạnh nhất theo chỉ số (lift/confidence/support)
    """
    if rules_df.empty:
        print("⚠️ Không có dữ liệu để vẽ biểu đồ.")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    top_rules = rules_df.sort_values(by=metric, ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    sns.barplot(x=metric, y=top_rules.index,
                data=top_rules, orient="h", palette="viridis")

    plt.yticks(
        range(top_n),
        [f"{', '.join(eval(str(a)))} → {', '.join(eval(str(c)))}" for a, c in zip(top_rules['antecedents'], top_rules['consequents'])]
    )

    plt.xlabel(metric.capitalize())
    plt.ylabel("Luật kết hợp")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"📊 Đã lưu biểu đồ: {output_path}")


def plot_lift_distribution(rules_df, output_path="results/plots/lift_distribution.png"):
    """
    Vẽ phân bố chỉ số Lift
    """
    if 'lift' not in rules_df.columns:
        print("⚠️ Không có cột 'lift' để vẽ phân bố.")
        return

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.figure(figsize=(8, 5))
    sns.histplot(rules_df['lift'], bins=30, kde=True, color='skyblue')
    plt.xlabel("Giá trị Lift")
    plt.ylabel("Tần suất")
    plt.title("Phân bố chỉ số Lift của các luật kết hợp")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"📈 Đã lưu biểu đồ phân bố Lift: {output_path}")

# ===============================
# 🔹 (Tuỳ chọn) HÀM LƯU LUẬT KẾT HỢP
# ===============================
# def save_rules(rules, output_path):
#     if not rules:
#         df = pd.DataFrame(columns=['antecedents', 'consequents', 'support', 'confidence', 'lift'])
#     else:
#         df = pd.DataFrame(rules)
#     df.to_csv(output_path, index=False, encoding='utf-8-sig')
# ===============================
# 🔹 PHÂN LOẠI LUẬT THEO LIFT & VẼ BIỂU ĐỒ
# ===============================
def visualize_lift_rules(rules_df, output_dir="results/plots"):
    """
    Phân loại luật kết hợp theo độ mạnh (Lift)
    và vẽ biểu đồ tổng hợp + top 10 luật mỗi nhóm.
    """
    import matplotlib.pyplot as plt
    import pandas as pd
    import os

    if rules_df.empty:
        print("⚠️ Không có dữ liệu để phân tích Lift.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # Phân loại luật
    rules_df["lift_category"] = pd.cut(
        rules_df["lift"],
        bins=[0, 10, 9999],
        labels=["Phổ biến (Lift ≤ 10)", "Đặc trưng mạnh (Lift > 10)"]
    )

    # Lưu file kết quả
    output_csv = os.path.join(output_dir, "classified_rules.csv")
    rules_df.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print(f"✅ Đã lưu kết quả phân loại luật tại: {output_csv}")

    # Vẽ biểu đồ tổng hợp
    summary = rules_df["lift_category"].value_counts()
    plt.figure(figsize=(7, 5))
    summary.plot(kind="bar", color=["skyblue", "salmon"])
    plt.title("Phân loại luật kết hợp theo độ mạnh (Lift)")
    plt.ylabel("Số lượng luật")
    plt.xticks(rotation=0)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "lift_summary.png"), dpi=300)
    plt.close()
    print("📊 Đã lưu biểu đồ tổng hợp lift_summary.png")

    # Hàm phụ vẽ top 10 luật trong mỗi nhóm
    def plot_top_rules_by_category(df, category, color):
        top_rules = df[df["lift_category"] == category].sort_values("lift", ascending=False).head(10)
        plt.figure(figsize=(10, 6))
        plt.barh(range(len(top_rules)), top_rules["lift"], color=color)
        plt.yticks(
            range(len(top_rules)),
            [f"{list(a)} → {list(c)}" for a, c in zip(top_rules["antecedents"], top_rules["consequents"])]
        )
        plt.gca().invert_yaxis()
        plt.xlabel("Lift")
        plt.title(f"Top 10 luật kết hợp ({category})")
        plt.tight_layout()
        filename = f"top_rules_{'pho_bien' if '≤' in category else 'dac_trung'}.png"
        plt.savefig(os.path.join(output_dir, filename), dpi=300)
        plt.close()
        print(f"📈 Đã lưu biểu đồ: {filename}")

    plot_top_rules_by_category(rules_df, "Phổ biến (Lift ≤ 10)", "skyblue")
    plot_top_rules_by_category(rules_df, "Đặc trưng mạnh (Lift > 10)", "salmon")
