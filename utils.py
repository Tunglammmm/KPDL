import re
import pandas as pd
from underthesea import word_tokenize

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
# 🔹 (Tuỳ chọn) HÀM LƯU LUẬT KẾT HỢP
# ===============================
# def save_rules(rules, output_path):
#     if not rules:
#         df = pd.DataFrame(columns=['antecedents', 'consequents', 'support', 'confidence', 'lift'])
#     else:
#         df = pd.DataFrame(rules)
#     df.to_csv(output_path, index=False, encoding='utf-8-sig')
