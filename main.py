import preprocessing
import apriori
import fpgrowth
from utils import visualize_lift_rules
import pandas as pd
import matplotlib.pyplot as plt
import os
import time


def main():
    print("== 📊 Topic Mining: Apriori & FP-Growth ==")
    transactions = preprocessing.preprocess_save()  # trả về list[list[str]]

    # ======================================================
    # 🔹 KHAI BÁO ĐƯỜNG DẪN LƯU KẾT QUẢ
    # ======================================================
    apriori_path = 'results/results_apriori.csv'
    fpgrowth_path = 'results/results_fpgrowth.csv'

    # ======================================================

    # ======================================================
    # 2️⃣ CHẠY FP-GROWTH
    # ======================================================
    print("\n🚀 Đang chạy FP-Growth...")
    start_fp = time.time()
    rules_fp = fpgrowth.run_fpgrowth_fast(
        transactions, min_support=0.035, min_confidence=0.6, output_path=fpgrowth_path
    )
    end_fp = time.time()
    time_fp = round(end_fp - start_fp, 2)
    print(f"⏱️ FP-Growth hoàn thành sau {time_fp} giây.")

    # 1️⃣ CHẠY APRIORI
    # ======================================================
    print("🚀 Đang chạy Apriori...")
    start_ap = time.time()
    rules_ap = apriori.run_apriori_fast(
        transactions, min_support=0.035, min_confidence=0.6, output_path=apriori_path
    )
    end_ap = time.time()
    time_ap = round(end_ap - start_ap, 2)
    print(f"⏱️ Apriori hoàn thành sau {time_ap} giây.")

    print("\n== ✅ Hoàn thành. Kiểm tra thư mục /results/ để xem file CSV ==")

    # ======================================================
    # 3️⃣ VẼ BIỂU ĐỒ LUẬT
    # ======================================================
    visualize_lift_rules(rules_fp)  # vẽ từ FP-Growth (top 10 + phân bố Lift)

    # ======================================================
    # 4️⃣ NHÓM TỪ KHÓA THÀNH CHỦ ĐỀ TIỀM ẨN
    # ======================================================
    try:
        print("\n🔍 Đang nhóm từ khóa thành các chủ đề tiềm ẩn...")
        fpgrowth.group_topics_from_rules(fpgrowth_path, lift_threshold=5.0)
    except Exception as e:
        print(f"⚠️ Không thể nhóm chủ đề: {e}")

    # ======================================================
    # 5️⃣ SO SÁNH 2 THUẬT TOÁN
    # ======================================================
    compare_algorithms_results(apriori_path, fpgrowth_path, time_ap, time_fp)

    print("\n== ✅ Hoàn thành pipeline FP-Growth ==")
    print("📁 Kết quả nằm trong thư mục /results/:")
    print("   ├─ results_apriori.csv         → Luật kết hợp (Apriori)")
    print("   ├─ results_fpgrowth.csv        → Luật kết hợp (FP-Growth)")
    print("   ├─ plots/                      → Các biểu đồ trực quan")
    print("   └─ topics_detected.csv         → Các chủ đề tiềm ẩn")


# ======================================================
# 🔹 HÀM SO SÁNH HIỆU NĂNG 2 THUẬT TOÁN
# ======================================================
def compare_algorithms_results(apriori_path, fpgrowth_path, time_ap, time_fp):
    print("\n📊 So sánh kết quả Apriori và FP-Growth...")

    apriori_df = pd.read_csv(apriori_path)
    fpgrowth_df = pd.read_csv(fpgrowth_path)

    comparison = pd.DataFrame([
        {
            "Thuật toán": "Apriori",
            "Số luật": len(apriori_df),
            "Lift TB": apriori_df["lift"].mean(),
            "Confidence TB": apriori_df["confidence"].mean(),
            "Thời gian (s)": time_ap
        },
        {
            "Thuật toán": "FP-Growth",
            "Số luật": len(fpgrowth_df),
            "Lift TB": fpgrowth_df["lift"].mean(),
            "Confidence TB": fpgrowth_df["confidence"].mean(),
            "Thời gian (s)": time_fp
        }
    ])

    print(comparison)
    os.makedirs("results/plots", exist_ok=True)

    # --- Biểu đồ so sánh số luật ---
    plt.figure(figsize=(7, 5))
    plt.bar(comparison["Thuật toán"], comparison["Số luật"], color=["#007ACC", "#FF7043"])
    plt.title("So sánh số lượng luật phát hiện")
    plt.ylabel("Số lượng luật")
    plt.tight_layout()
    plt.savefig("results/plots/comparison_rule_count.png", dpi=300)
    plt.close()

    # --- Biểu đồ so sánh Lift trung bình ---
    plt.figure(figsize=(7, 5))
    plt.bar(comparison["Thuật toán"], comparison["Lift TB"], color=["#00897B", "#FFA726"])
    plt.title("So sánh Lift trung bình")
    plt.ylabel("Giá trị Lift")
    plt.tight_layout()
    plt.savefig("results/plots/comparison_avg_lift.png", dpi=300)
    plt.close()

    # --- Biểu đồ so sánh Confidence trung bình ---
    plt.figure(figsize=(7, 5))
    plt.bar(comparison["Thuật toán"], comparison["Confidence TB"], color=["#5E35B1", "#FFB300"])
    plt.title("So sánh Confidence trung bình")
    plt.ylabel("Confidence")
    plt.tight_layout()
    plt.savefig("results/plots/comparison_avg_conf.png", dpi=300)
    plt.close()

    # --- Biểu đồ so sánh thời gian ---
    plt.figure(figsize=(7, 5))
    plt.bar(comparison["Thuật toán"], comparison["Thời gian (s)"], color=["#009688", "#EF5350"])
    plt.title("So sánh thời gian thực thi")
    plt.ylabel("Thời gian (giây)")
    plt.tight_layout()
    plt.savefig("results/plots/comparison_time.png", dpi=300)
    plt.close()

    print("✅ Đã lưu các biểu đồ so sánh vào results/plots/")
        # --- Biểu đồ tổng hợp 4 chỉ số ---
    plt.figure(figsize=(9, 6))

    metrics = ["Số luật", "Lift TB", "Confidence TB", "Thời gian (s)"]
    apriori_values = comparison.iloc[0][metrics].values
    fpgrowth_values = comparison.iloc[1][metrics].values

    bar_width = 0.35
    x = range(len(metrics))

    plt.bar([i - bar_width/2 for i in x], apriori_values, width=bar_width, label="Apriori", color="#42A5F5")
    plt.bar([i + bar_width/2 for i in x], fpgrowth_values, width=bar_width, label="FP-Growth", color="#FF7043")

    plt.xticks(x, metrics)
    plt.title("So sánh tổng hợp giữa Apriori và FP-Growth")
    plt.ylabel("Giá trị tương đối")
    plt.legend()
    plt.tight_layout()
    plt.savefig("results/plots/comparison_overview.png", dpi=300)
    plt.close()

    print("📊 Đã lưu biểu đồ tổng hợp: results/plots/comparison_overview.png")
        # --- Vẽ bảng so sánh thành hình ảnh ---
    fig, ax = plt.subplots(figsize=(7, 1.5))
    ax.axis("tight")
    ax.axis("off")

    # Chuyển DataFrame sang dạng bảng
    table_data = comparison.round(3).values.tolist()
    columns = comparison.columns.tolist()

    table = ax.table(
        cellText=table_data,
        colLabels=columns,
        loc="center",
        cellLoc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.5)

    # Tô màu header cho đẹp
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1976D2")
            cell.set_text_props(color="white", weight="bold")

    plt.title("So sánh kết quả Apriori và FP-Growth", fontsize=12, pad=12)
    plt.savefig("results/plots/comparison_table.png", dpi=300, bbox_inches="tight")
    plt.close()

    print("📋 Đã lưu bảng so sánh dạng hình ảnh: results/plots/comparison_table.png")


if __name__ == '__main__':
    main()
