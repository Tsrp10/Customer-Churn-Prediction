Customer Churn Prediction

Overview:
This project predicts whether a customer is likely to leave a telecom service using Machine Learning.

Tools Used:
1. Python
2. Pandas
3. Matplotlib
4. Seaborn
5. Scikit-Learn
6. XGBoost
7. VS Code

Dataset:
Customer Churn Dataset

Total Records: 7043
Target Column: Churn Value

Steps Performed:
1. Loaded and explored the dataset
2. Cleaned unnecessary columns
3. Handled missing values
4. Performed Exploratory Data Analysis (EDA)
5. Converted categorical data into numerical format
6. Split the dataset into training and testing data
7. Trained multiple Machine Learning models
8. Compared model performance


EDA Observations:
1. Month-to-Month customers had the highest churn rate.
2. Customers with higher monthly charges were more likely to churn.
3. Customers with lower tenure were more likely to leave the service.

Models Used:
1. Logistic Regression
2. Random Forest
3. XGBoost


Results:

| Model               | Accuracy |
| ------------------- | -------- |
| Logistic Regression | 90.90%   |
| Random Forest       | 93.03%   |
| XGBoost             | 91.12%   |

Random Forest gave the best results.

Challenges Faced:
1. Handling missing values in Total Charges.
2. Converting categorical columns into numerical values.
3. Understanding which features affect customer churn.
4. Comparing different machine learning models.

What I Learned:
Data cleaning using Pandas
Exploratory Data Analysis (EDA)
Logistic Regression
Random Forest
XGBoost
Model evaluation using Accuracy, Recall and ROC-AUC


Conclusion:
The project successfully predicted customer churn. Random Forest achieved the highest accuracy and performed better than the other models.
