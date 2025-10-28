import pandas as pd
import os
import utils  # Đã hỗ trợ tiếng Việt trong file utils.py
import numpy as np  # Cần cho việc kiểm tra NaN

# ======================================================
# 🔹 HÀM LOAD DỮ LIỆU
# ======================================================
def load_dataset(path="data/news_dataset.csv"):
    """
    Đọc file CSV tiếng Việt, tự động xác định cột chứa nội dung văn bản
    """
    if not os.path.exists(path):
        print(f"⚠️ File không tồn tại tại đường dẫn: {path}")
        return pd.DataFrame({'content': []})

    # Đọc file linh hoạt (bỏ qua lỗi dòng)
    try:
        df = pd.read_csv(path, encoding='utf-8', header=None, engine='python', on_bad_lines='skip', sep=',', quotechar='"')
    except Exception:
        try:
            df = pd.read_csv(path, encoding='latin1', header=None, engine='python', on_bad_lines='skip', sep=',', quotechar='"')
        except Exception:
            print("❌ Lỗi nghiêm trọng khi đọc file CSV.")
            return pd.DataFrame({'content': []})

    # ==================================================
    # 🚀 TỰ ĐỘNG XÁC ĐỊNH CỘT CHỨA NỘI DUNG
    # ==================================================
    best_column_index = -1
    max_unique_tokens = 0

    for i in range(min(df.shape[1], 20)):
        column_data = df.iloc[:, i].fillna('').astype(str).tolist()
        sample_tokens = []

        # Chỉ lấy tối đa 100 dòng đầu để ước lượng
        for text in column_data[:100]:
            tokens = utils.tokenize(text)
            sample_tokens.extend(tokens)

        unique_tokens = len(set(sample_tokens))

        # Cột có nhiều từ khóa khác nhau nhất -> xác định là cột nội dung
        if unique_tokens > max_unique_tokens:
            max_unique_tokens = unique_tokens
            best_column_index = i

    if best_column_index != -1 and max_unique_tokens > 50:
        texts = df.iloc[:, best_column_index].fillna('').astype(str).tolist()
        df_result = pd.DataFrame({'content': texts})
        print(f"✅ Xác định cột nội dung tại index {best_column_index} ({max_unique_tokens} từ khóa duy nhất).")
    else:
        print("❌ Không thể xác định được cột nội dung chính xác.")
        return pd.DataFrame({'content': []})

    print(f"✅ Đã tải {len(df_result)} dòng dữ liệu văn bản (bằng pandas).")
    return df_result


# ======================================================
# 🔹 HÀM CHUYỂN DỮ LIỆU THÀNH TRANSACTIONS
# ======================================================
def to_transactions(df):
    """
    Biến mỗi dòng văn bản thành một giao dịch gồm các từ khóa duy nhất
    """
    transactions = []

    for txt in df['content']:
        if not isinstance(txt, str) or not txt.strip():
            continue

        tokens = utils.tokenize(txt)  # Dùng tokenizer tiếng Việt từ utils.py

        if tokens:
            # Loại bỏ từ trùng trong cùng một văn bản
            transactions.append(list(set(tokens)))

    return transactions


# ======================================================
# 🔹 HÀM TIỀN XỬ LÝ VÀ LƯU KẾT QUẢ
# ======================================================
def preprocess_save(input_path="data/news_dataset.csv", output_path="data/transactions.csv"):
    """
    Thực hiện toàn bộ pipeline tiền xử lý:
    - Load dữ liệu
    - Tách từ tiếng Việt
    - Lưu kết quả thành CSV dạng giao dịch
    """
    df = load_dataset(input_path)
    transactions = to_transactions(df)

    if transactions:
        # Mỗi giao dịch là 1 dòng (các token cách nhau bởi dấu phẩy)
        transaction_strings = [','.join(t) for t in transactions]
        pd.DataFrame({'transaction': transaction_strings}).to_csv(output_path, index=False, encoding='utf-8-sig')

        print("📋 Ví dụ 5 giao dịch hợp lệ đầu tiên:")
        for t in transactions[:5]:
            print(t)

        print(f"✅ Đã lưu {len(transactions)} giao dịch vào: {output_path}")
    else:
        print("❌ CẢNH BÁO: Không tạo được giao dịch hợp lệ.")
        print(f"✅ Đã lưu 0 giao dịch vào {output_path}")

    return transactions


# ======================================================
# 🔹 MAIN TEST
# ======================================================
if __name__ == '__main__':
    preprocess_save("data/news_dataset.csv", "data/transactions_vi.csv")
