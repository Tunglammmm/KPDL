
# TopicMining_AssociationRules

## Mô tả
Project demo khai phá luật kết hợp (Apriori & FP-Growth) trên dữ liệu tiếng Việt (Python thuần) - xuất kết quả sang CSV.

## Cách chạy (Windows)
1. Giải nén `TopicMining_AssociationRules.zip`.
2. Mở Command Prompt trong thư mục dự án.
3. (Tùy chọn) Tạo môi trường ảo:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
4. Cài thư viện (chỉ pandas cần thiết để dễ đọc/ghi file CSV):
   ```
   pip install -r requirements.txt
   ```
5. Chạy chương trình:
   ```
   python main.py
   ```

## Kết quả
- results/results_apriori.csv
- results/results_fpgrowth.csv

(Các dòng kết quả có dạng: antecedents -> consequents, support, confidence, lift)
"# KPDL" 
