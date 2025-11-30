import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score
import pickle
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Đọc dữ liệu từ file Excel
# Bạn có thể sử dụng file Excel thực tế của mình

df = pd.read_excel('Data_Train.xlsx')
print(f"Đã đọc dữ liệu từ file Excel: {len(df)} dòng")
print(f"Các cột: {df.columns.tolist()}")
# Xử lý dữ liệu
def preprocess_data(df):
    # Copy dataframe
    data = df.copy()
    
    print("Bắt đầu xử lý dữ liệu...")
    
    # Xử lý Date_of_Journey
    data['Journey_date'] = pd.to_datetime(data['Date_of_Journey'], format='%d/%m/%Y', errors='coerce')
    data['Journey_day'] = data['Journey_date'].dt.day
    data['Journey_month'] = data['Journey_date'].dt.month
    data['Journey_year'] = data['Journey_date'].dt.year
    
    # Xử lý Dep_Time - chỉ định format rõ ràng
    data['Dep_hour'] = pd.to_datetime(data['Dep_Time'], format='%H:%M', errors='coerce').dt.hour
    data['Dep_min'] = pd.to_datetime(data['Dep_Time'], format='%H:%M', errors='coerce').dt.minute
    
    # Xử lý Arrival_Time - chỉ định format rõ ràng  
    data['Arrival_hour'] = pd.to_datetime(data['Arrival_Time'], format='%H:%M', errors='coerce').dt.hour
    data['Arrival_min'] = pd.to_datetime(data['Arrival_Time'], format='%H:%M', errors='coerce').dt.minute
    
    # Xử lý Duration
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
    
    # Xử lý Total_Stops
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
    
    # One-hot encoding cho Airline
    airline_dummies = pd.get_dummies(data['Airline'], prefix='Airline')
    data = pd.concat([data, airline_dummies], axis=1)
    
    # One-hot encoding cho Source
    source_dummies = pd.get_dummies(data['Source'], prefix='Source')
    data = pd.concat([data, source_dummies], axis=1)
    
    # One-hot encoding cho Destination
    dest_dummies = pd.get_dummies(data['Destination'], prefix='Destination')
    data = pd.concat([data, dest_dummies], axis=1)
    
    # Drop các cột không cần thiết
    columns_to_drop = ['Airline', 'Date_of_Journey', 'Source', 'Destination', 
                       'Dep_Time', 'Arrival_Time', 'Duration', 'Journey_date', 
                       'Duration_minutes']
    
    # Thêm các cột có thể có trong dữ liệu
    if 'Route' in data.columns:
        columns_to_drop.append('Route')
    if 'Additional_Info' in data.columns:
        columns_to_drop.append('Additional_Info')
    
    # Chỉ drop các cột tồn tại
    columns_to_drop = [col for col in columns_to_drop if col in data.columns]
    data.drop(columns_to_drop, axis=1, inplace=True)
    
    print(f"Số lượng features sau xử lý: {len(data.columns)}")
    print(f"Các features: {data.columns.tolist()}")
    
    return data

# Preprocess data
df_processed = preprocess_data(df)

# Tách features và target
X = df_processed.drop('Price', axis=1)
y = df_processed['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Model
model = RandomForestRegressor(n_estimators=100, random_state=42, max_depth=10, min_samples_split=5)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: {mae:.2f}")
print(f"R2 Score: {r2:.4f}")

# Lưu model
with open('flight_rf.pkl', 'wb') as f:
    pickle.dump(model, f)

# Lưu danh sách features
feature_columns = list(X.columns)
with open('feature_columns.pkl', 'wb') as f:
    pickle.dump(feature_columns, f)

print("\nModel đã được lưu thành công!")
print(f"Số lượng features: {len(feature_columns)}")
print(f"Features: {feature_columns}")