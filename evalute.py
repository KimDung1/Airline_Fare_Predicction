import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (mean_absolute_error, mean_squared_error, 
                             r2_score, mean_absolute_percentage_error)
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')

# Set style cho đồ thị
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 70)
print("📊 ĐÁNH GIÁ ĐỘ CHÍNH XÁC MODEL DỰ ĐOÁN GIÁ VÉ MÁY BAY")
print("=" * 70)

# Load model và data
try:
    model = pickle.load(open("flight_rf.pkl", "rb"))
    print("\n✅ Model loaded successfully!")
except:
    print("\n❌ Không tìm thấy model. Vui lòng chạy train_model.py trước!")
    exit()

# Load dữ liệu

df = pd.read_excel('Data_Train.xlsx')
print(f"✅ Đã đọc dữ liệu: {len(df)} dòng")


# Preprocess data (giống train_model.py)
def preprocess_data(df):
    data = df.copy()
    
    # Date features
    data['Journey_date'] = pd.to_datetime(data['Date_of_Journey'], format='%d/%m/%Y', errors='coerce')
    data['Journey_day'] = data['Journey_date'].dt.day
    data['Journey_month'] = data['Journey_date'].dt.month
    data['Journey_year'] = data['Journey_date'].dt.year
    
    # Time features
    data['Dep_hour'] = pd.to_datetime(data['Dep_Time'], format='%H:%M', errors='coerce').dt.hour
    data['Dep_min'] = pd.to_datetime(data['Dep_Time'], format='%H:%M', errors='coerce').dt.minute
    data['Arrival_hour'] = pd.to_datetime(data['Arrival_Time'], format='%H:%M', errors='coerce').dt.hour
    data['Arrival_min'] = pd.to_datetime(data['Arrival_Time'], format='%H:%M', errors='coerce').dt.minute
    
    # Duration
    duration_list = []
    for i in data['Duration']:
        if pd.isna(i):
            duration_list.append(0)
            continue
        try:
            if 'h' in str(i) and 'm' in str(i):
                hours = int(str(i).split('h')[0].strip())
                minutes = int(str(i).split('h')[1].split('m')[0].strip())
            elif 'h' in str(i):
                hours = int(str(i).split('h')[0].strip())
                minutes = 0
            elif 'm' in str(i):
                hours = 0
                minutes = int(str(i).split('m')[0].strip())
            else:
                hours = 0
                minutes = 0
            duration_list.append(hours * 60 + minutes)
        except:
            duration_list.append(0)
    
    data['Duration_minutes'] = duration_list
    data['Duration_hours'] = data['Duration_minutes'] // 60
    data['Duration_mins'] = data['Duration_minutes'] % 60
    
    # Total Stops
    def convert_stops(val):
        if pd.isna(val):
            return 0
        val = str(val).lower()
        if 'non' in val or val == '0':
            return 0
        elif '1' in val:
            return 1
        elif '2' in val:
            return 2
        elif '3' in val:
            return 3
        elif '4' in val:
            return 4
        else:
            return 0
    
    data['Total_Stops'] = data['Total_Stops'].apply(convert_stops)
    
    # One-hot encoding
    airline_dummies = pd.get_dummies(data['Airline'], prefix='Airline')
    data = pd.concat([data, airline_dummies], axis=1)
    
    source_dummies = pd.get_dummies(data['Source'], prefix='Source')
    data = pd.concat([data, source_dummies], axis=1)
    
    dest_dummies = pd.get_dummies(data['Destination'], prefix='Destination')
    data = pd.concat([data, dest_dummies], axis=1)
    
    # Drop columns
    columns_to_drop = ['Airline', 'Date_of_Journey', 'Source', 'Destination', 
                       'Dep_Time', 'Arrival_Time', 'Duration', 'Journey_date', 
                       'Duration_minutes']
    
    if 'Route' in data.columns:
        columns_to_drop.append('Route')
    if 'Additional_Info' in data.columns:
        columns_to_drop.append('Additional_Info')
    
    columns_to_drop = [col for col in columns_to_drop if col in data.columns]
    data.drop(columns_to_drop, axis=1, inplace=True)
    
    return data

# Preprocess
df_processed = preprocess_data(df)
X = df_processed.drop('Price', axis=1)
y = df_processed['Price']

print(f"\n📊 Thông tin dữ liệu:")
print(f"   - Số mẫu: {len(X)}")
print(f"   - Số features: {len(X.columns)}")
print(f"   - Giá trung bình: ₹{y.mean():,.2f}")
print(f"   - Giá min: ₹{y.min():,.2f}")
print(f"   - Giá max: ₹{y.max():,.2f}")

# Predictions
y_pred = model.predict(X)

# Tính các metrics
print("\n" + "=" * 70)
print("📈 CÁC CHỈ SỐ ĐÁNH GIÁ")
print("=" * 70)

# 1. Mean Absolute Error (MAE)
mae = mean_absolute_error(y, y_pred)
print(f"\n1️⃣  Mean Absolute Error (MAE): ₹{mae:,.2f}")
print(f"   → Trung bình sai lệch: ₹{mae:,.2f}")
print(f"   → Phần trăm so với giá TB: {(mae/y.mean())*100:.2f}%")

# 2. Root Mean Squared Error (RMSE)
rmse = np.sqrt(mean_squared_error(y, y_pred))
print(f"\n2️⃣  Root Mean Squared Error (RMSE): ₹{rmse:,.2f}")
print(f"   → Độ lệch chuẩn của sai số: ₹{rmse:,.2f}")

# 3. R² Score
r2 = r2_score(y, y_pred)
print(f"\n3️⃣  R² Score: {r2:.4f}")
if r2 >= 0.9:
    print(f"   → Xuất sắc! Model giải thích được {r2*100:.2f}% biến động giá")
elif r2 >= 0.7:
    print(f"   → Tốt! Model giải thích được {r2*100:.2f}% biến động giá")
elif r2 >= 0.5:
    print(f"   → Trung bình. Model giải thích được {r2*100:.2f}% biến động giá")
elif r2 >= 0:
    print(f"   → Yếu. Model chỉ giải thích được {r2*100:.2f}% biến động giá")
else:
    print(f"   → Rất yếu. Model kém hơn cả dự đoán bằng giá trung bình")
    print(f"   → Cần thêm dữ liệu hoặc cải thiện features")

# 4. Mean Absolute Percentage Error (MAPE)
try:
    mape = mean_absolute_percentage_error(y, y_pred) * 100
    print(f"\n4️⃣  Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
    if mape < 10:
        print(f"   → Xuất sắc! Sai số dưới 10%")
    elif mape < 20:
        print(f"   → Tốt! Sai số dưới 20%")
    elif mape < 30:
        print(f"   → Chấp nhận được. Sai số dưới 30%")
    else:
        print(f"   → Cần cải thiện. Sai số trên 30%")
except:
    print(f"\n4️⃣  Mean Absolute Percentage Error (MAPE): Không tính được")

# 5. Accuracy trong khoảng
def accuracy_within_range(y_true, y_pred, threshold):
    return np.mean(np.abs(y_true - y_pred) <= threshold) * 100

acc_1000 = accuracy_within_range(y, y_pred, 1000)
acc_2000 = accuracy_within_range(y, y_pred, 2000)
acc_5000 = accuracy_within_range(y, y_pred, 5000)

print(f"\n5️⃣  Độ chính xác trong khoảng:")
print(f"   → Sai số ≤ ₹1,000: {acc_1000:.2f}%")
print(f"   → Sai số ≤ ₹2,000: {acc_2000:.2f}%")
print(f"   → Sai số ≤ ₹5,000: {acc_5000:.2f}%")

# Cross-validation (nếu có đủ dữ liệu)
if len(X) >= 10:
    print(f"\n6️⃣  Cross-Validation (5-fold):")
    try:
        cv_scores = cross_val_score(model, X, y, cv=min(5, len(X)//2), 
                                    scoring='r2', n_jobs=-1)
        print(f"   → R² scores: {[f'{s:.4f}' for s in cv_scores]}")
        print(f"   → Trung bình: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    except Exception as e:
        print(f"   → Không thể thực hiện CV: {str(e)}")

# Phân tích sai số
errors = y - y_pred
print(f"\n" + "=" * 70)
print("🔍 PHÂN TÍCH SAI SỐ")
print("=" * 70)
print(f"Sai số trung bình: ₹{errors.mean():,.2f}")
print(f"Độ lệch chuẩn sai số: ₹{errors.std():,.2f}")
print(f"Sai số min (dự đoán cao hơn): ₹{errors.min():,.2f}")
print(f"Sai số max (dự đoán thấp hơn): ₹{errors.max():,.2f}")

# So sánh một vài mẫu
print(f"\n" + "=" * 70)
print("📋 MỘT SỐ DỰ ĐOÁN MẪU")
print("=" * 70)
comparison = pd.DataFrame({
    'Giá thực tế': y.values,
    'Giá dự đoán': y_pred.round(2),
    'Sai số': (y - y_pred).round(2),
    'Sai số %': ((np.abs(y - y_pred) / y) * 100).round(2)
})
print(comparison.head(10).to_string())

# Vẽ biểu đồ
print(f"\n📊 Đang tạo biểu đồ...")

fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Đánh Giá Model Dự Đoán Giá Vé Máy Bay', fontsize=16, fontweight='bold')

# 1. Actual vs Predicted
axes[0, 0].scatter(y, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
axes[0, 0].plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2, label='Dự đoán hoàn hảo')
axes[0, 0].set_xlabel('Giá thực tế (₹)', fontsize=12)
axes[0, 0].set_ylabel('Giá dự đoán (₹)', fontsize=12)
axes[0, 0].set_title(f'Giá thực tế vs Dự đoán (R² = {r2:.4f})', fontsize=12, fontweight='bold')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# 2. Residual plot
residuals = y - y_pred
axes[0, 1].scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[0, 1].set_xlabel('Giá dự đoán (₹)', fontsize=12)
axes[0, 1].set_ylabel('Sai số (₹)', fontsize=12)
axes[0, 1].set_title('Phân phối sai số', fontsize=12, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# 3. Error distribution
axes[1, 0].hist(residuals, bins=20, edgecolor='black', alpha=0.7)
axes[1, 0].axvline(x=0, color='r', linestyle='--', lw=2, label='Không sai số')
axes[1, 0].set_xlabel('Sai số (₹)', fontsize=12)
axes[1, 0].set_ylabel('Tần suất', fontsize=12)
axes[1, 0].set_title(f'Phân phối sai số (MAE = ₹{mae:,.0f})', fontsize=12, fontweight='bold')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# 4. Feature importance (top 10)
try:
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False).head(10)
    
    axes[1, 1].barh(feature_importance['Feature'], feature_importance['Importance'])
    axes[1, 1].set_xlabel('Độ quan trọng', fontsize=12)
    axes[1, 1].set_title('Top 10 Features quan trọng nhất', fontsize=12, fontweight='bold')
    axes[1, 1].invert_yaxis()
    axes[1, 1].grid(True, alpha=0.3, axis='x')
except:
    axes[1, 1].text(0.5, 0.5, 'Không có thông tin\nFeature Importance', 
                    ha='center', va='center', fontsize=14)
    axes[1, 1].axis('off')

plt.tight_layout()
plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
print("✅ Đã lưu biểu đồ: model_evaluation.png")

# Kết luận
print(f"\n" + "=" * 70)
print("💡 KẾT LUẬN VÀ KHUYẾN NGHỊ")
print("=" * 70)

if r2 < 0:
    print("\n⚠️  Model hiện tại có hiệu suất RẤT THẤP!")
    print("\n🔧 Khuyến nghị cải thiện:")
    print("   1. Thu thập NHIỀU dữ liệu hơn (ít nhất 500-1000 dòng)")
    print("   2. Kiểm tra chất lượng dữ liệu (giá trị thiếu, outliers)")
    print("   3. Thêm features mới (khoảng cách bay, mùa cao điểm, v.v.)")
    print("   4. Thử các model khác (XGBoost, LightGBM, Neural Network)")
    print("   5. Điều chỉnh hyperparameters của Random Forest")
elif r2 < 0.5:
    print("\n⚠️  Model cần cải thiện đáng kể")
    print("\n🔧 Khuyến nghị:")
    print("   1. Tăng số lượng dữ liệu training")
    print("   2. Feature engineering tốt hơn")
    print("   3. Hyperparameter tuning")
elif r2 < 0.7:
    print("\n✅ Model đang hoạt động ở mức trung bình")
    print("\n🔧 Có thể cải thiện thêm bằng:")
    print("   1. Thêm dữ liệu")
    print("   2. Feature selection tốt hơn")
    print("   3. Ensemble methods")
else:
    print("\n🎉 Model đang hoạt động TỐT!")
    print("\n✨ Tiếp tục duy trì và cải thiện:")
    print("   1. Cập nhật dữ liệu định kỳ")
    print("   2. Monitor performance")
    print("   3. A/B testing")

print("\n" + "=" * 70)
print("✅ HOÀN THÀNH ĐÁNH GIÁ MODEL")
print("=" * 70)