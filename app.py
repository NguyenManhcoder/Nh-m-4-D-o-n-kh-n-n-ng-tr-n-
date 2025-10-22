import gradio as gr
import joblib
import pandas as pd
import numpy as np
import os

# Load đặc trưng
feature_columns = joblib.load("feature_columns.pkl")

# Load mô hình
models = {
    "Logistic Regression": joblib.load("Logistic_Regression_model.pkl"),
    "Random Forest": joblib.load("Random_Forest_model.pkl"),
    "XGBoost": joblib.load("XGBoost_model.pkl"),
    "KNN": joblib.load("KNN_model.pkl")
}

# Load scaler nếu có
scaler = joblib.load("scaler.pkl") if os.path.exists("scaler.pkl") else None

# Các đặc trưng phân loại
categorical_options = {
    "Tt_hon_nhan": ["có gia đình", "độc thân", "ly hôn", "góa"],
    "Ts_the_chap": ["có tài sản thế chấp", "không có tài sản thế chấp"],
    "Tt_sh_nha": ["đã sở hữu nhà ở", "chưa sở hữu nhà ở"],
    "Muc_dich_vay": ["tiêu dùng", "học tập", "mua xe", "đầu tư chứng khoán", "sản xuất kinh doanh", "mua nhà"],
    "Cm_thu_nhap": ["có chứng minh thu nhập", "không có chứng minh thu nhập"],
    "Trinh_do_hoc_van": ["tiến sĩ", "thạc sĩ", "đại học", "cấp ba"]
}

# Hàm dự đoán
def predict_customer(model_name, *args):
    input_dict = {}
    for i, col in enumerate(feature_columns):
        val = args[i]
        input_dict[col] = np.nan if val in ["", None] else val

    df = pd.DataFrame([input_dict])
    try:
        df_scaled = scaler.transform(df) if scaler else df
    except:
        df_scaled = df

    model = models[model_name]
    try:
        pred = int(model.predict(df_scaled)[0])
        label_map = {
            0: "Không có khả năng trả nợ",
            1: "Có thể trả nợ",
            2: "Chắc chắn trả được nợ"
        }
        return f"{pred} – {label_map.get(pred, 'Không xác định')}"
    except Exception as e:
        return f"Lỗi: {str(e)}"

import gradio as gr

# Tạo giao diện Gradio với thiết kế chuyên nghiệp hơn
demo = gr.Blocks(theme="compact")
with demo:
    gr.Markdown("""
    <h1 style='text-align: center; color: #4CAF50;'>🏦 DỰ ĐOÁN KHẢ NĂNG TRẢ NỢ</h1>
    <p style='text-align: center; font-size: 18px;'>Nhập thông tin khách hàng để dự đoán khả năng trả nợ. Chọn mô hình dự đoán phù hợp và nhấn nút để xem kết quả.</p>
    """)

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            gr.Number(label="Tuổi", value=30, interactive=True)
            gr.Number(label="Thu nhập", value=15000000, interactive=True)
            gr.Number(label="Khoản vay", value=5000000, interactive=True)
            gr.Number(label="Số lần trả trễ", value=2, interactive=True)
            gr.Number(label="Số ngày chậm", value=10, interactive=True)
            gr.Number(label="Thời gian làm việc (năm)", value=5, interactive=True)
            gr.Number(label="Số người phụ thuộc", value=2, interactive=True)
            gr.Number(label="Tài sản", value=20000000, interactive=True)
            gr.Number(label="Nợ hiện tại", value=10000000, interactive=True)

        with gr.Column(scale=1):
            gr.Dropdown(label="Tình trạng hôn nhân", choices=["Độc thân", "Kết hôn", "Ly hôn"], value="Độc thân", interactive=True)
            gr.Dropdown(label="Tài sản thế chấp", choices=["Có", "Không"], value="Có", interactive=True)
            gr.Dropdown(label="Tình trạng sở hữu nhà", choices=["Có", "Không"], value="Có", interactive=True)

    gr.Dropdown(label="Chọn mô hình dự đoán", choices=["Logistic Regression", "Random Forest", "XGBoost", "KNN"], value="Logistic Regression", interactive=True)
    gr.Button("Nhấn nút để dự đoán", variant="primary")
    gr.Textbox(label="Kết quả dự đoán", interactive=False)

# Khởi chạy ứng dụng
demo.launch()