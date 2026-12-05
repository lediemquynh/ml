import os
import pandas as pd


train_df = pd.read_csv('titanic/train.csv')
test_df = pd.read_csv('titanic/test.csv')

# Quy ước: Nữ (female) = 1, Nam (male) = 0
train_df['Sex'] = train_df['Sex'].map({'female': 1, 'male': 0})
test_df['Sex'] = test_df['Sex'].map({'female': 1, 'male': 0})

# 1. Tính giá trị trung vị của cột Age CHỈ TRÊN TẬP TRAIN
age_median = train_df['Age'].median()
print("Tuổi trung vị tính từ tập Train là:", age_median)

# 2. Lấp các ô trống trong tập Train bằng giá trị này
train_df['Age'] = train_df['Age'].fillna(age_median)

# 3. Lấp các ô trống trong tập Test bằng CÙNG giá trị đó
test_df['Age'] = test_df['Age'].fillna(age_median)

# 1. Tạo cột FamilySize cho cả Train và Test
train_df['FamilySize'] = train_df['SibSp'] + train_df['Parch'] + 1
test_df['FamilySize'] = test_df['SibSp'] + test_df['Parch'] + 1

# 2. Co dãn FamilySize về đoạn [0.0, 1.0] (tính min/max trên Train)
fam_min = train_df['FamilySize'].min()
fam_max = train_df['FamilySize'].max()

train_df['FamilySize'] = (train_df['FamilySize'] - fam_min) / (fam_max - fam_min)
test_df['FamilySize'] = (test_df['FamilySize'] - fam_min) / (fam_max - fam_min)
# 1. Điền 2 ô trống ở tập Train bằng cảng phổ biến nhất ('S')
train_df['Embarked'] = train_df['Embarked'].fillna('S')
test_df['Embarked'] = test_df['Embarked'].fillna('S')

# 2. One-Hot Encoding bằng hàm pd.get_dummies của pandas
# (Tạo ra các cột Embarked_C, Embarked_Q, Embarked_S chứa 0 và 1)
train_df = pd.get_dummies(train_df, columns=['Embarked'], prefix='Embarked', dtype=int)
test_df = pd.get_dummies(test_df, columns=['Embarked'], prefix='Embarked', dtype=int)

# 1. Co dãn cột Age (Tuổi)
age_min = train_df['Age'].min()
age_max = train_df['Age'].max()

train_df['Age'] = (train_df['Age'] - age_min) / (age_max - age_min)
test_df['Age'] = (test_df['Age'] - age_min) / (age_max - age_min)

# 2. Co dãn cột Fare (Giá vé)
# (Lưu ý: tập test có thể khuyết 1 ô Fare, nên lấp bằng median của train trước)
test_df['Fare'] = test_df['Fare'].fillna(train_df['Fare'].median())

fare_min = train_df['Fare'].min()
fare_max = train_df['Fare'].max()

train_df['Fare'] = (train_df['Fare'] - fare_min) / (fare_max - fare_min)
test_df['Fare'] = (test_df['Fare'] - fare_min) / (fare_max - fare_min)

# Bộ đặc trưng hoàn chỉnh:
features = [
    'Pclass', 
    'Sex', 
    'Age', 
    'Fare', 
    'FamilySize', 
    'Embarked_C', 
    'Embarked_Q', 
    'Embarked_S'
]

X_train = train_df[features]
y_train = train_df['Survived']
X_test = test_df[features]

# 1. Gọi thư viện
from sklearn.linear_model import LogisticRegression

# 2. Khởi tạo mô hình
model = LogisticRegression()

# 3. Huấn luyện mô hình trên tập Train (tìm ra các trọng số w)
model.fit(X_train, y_train)

# 4. Dự đoán nhãn (0 hoặc 1) trên tập Test
y_pred = model.predict(X_test)

import pandas as pd

submission = pd.DataFrame({
    'PassengerId': test_df['PassengerId'],
    'Survived': y_pred
})

submission.to_csv('submission.csv', index=False)
print("Đã tạo file submission.csv thành công!")