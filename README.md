# New_york_city_taxi_fare_prediction
New York City Taxi Fare Prediction using Deep Feedforward Neural Networks. Implementing data preprocessing, EDA, feature engineering, model training, and regression evaluation using Python and TensorFlow.

### Project Overview
This project focuses on predicting New York City taxi fares using a Deep Feedforward Neural Network (DNN). It uses trip-related information such as pickup and drop-off coordinates, pickup datetime, and passenger count to estimate taxi fares.

The project demonstrates an end-to-end machine learning workflow, including data preprocessing, exploratory data analysis, feature engineering, feature scaling, model training, hyperparameter tuning, and model evaluation.

### Objectives
- Understand and analyze the NYC Taxi Fare dataset.
- Perform Exploratory Data Analysis (EDA).
- Handle missing values and anomalous observations.
- Engineer geographical and temporal features.
- Calculate trip distance using the Haversine formula.
- Build a Deep Feedforward Neural Network.
- Train and evaluate the regression model.
- Analyze model performance using appropriate evaluation metrics.

### Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- TensorFlow / Keras
- Scikit-learn
- Jupyter Notebook

### Project Structure
```text
New-York-City-Taxi-Fare-Prediction/
│
├── new_york_city_taxi_fare_prediction.ipynb
├── Lab_Assignment_02_Taxi_Fare_Prediction_Report.pdf
├── README.md
└── .gitignore
```

### Dataset
The project uses the New York City Taxi Fare Prediction dataset from Kaggle.

Dataset Link:
https://www.kaggle.com/competitions/new-york-city-taxi-fare-prediction

Download the dataset from Kaggle and place the required training data in the appropriate location before executing the notebook.

### Methodology
1. Dataset Loading and Understanding
2. Exploratory Data Analysis
3. Data Preprocessing
4. Anomaly Detection
5. Feature Engineering
6. Feature Scaling
7. Train, Validation and Test Split
8. Deep Feedforward Neural Network Development
9. Model Training
10. Hyperparameter Tuning
11. Model Evaluation
12. Prediction and Deployment Preparation

### Model Architecture
The proposed Deep Feedforward Neural Network consists of:

- Input Layer
- Dense Layer (128 neurons, ReLU)
- Batch Normalization
- Dropout
- Dense Layer (64 neurons, ReLU)
- Batch Normalization
- Dropout
- Dense Layer (32 neurons, ReLU)
- Batch Normalization
- Dropout
- Output Layer (1 neuron, Linear Activation)

### Evaluation Metrics
The model is evaluated using:
- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

### How to Run
1. Clone this repository.
2. Install the required Python libraries.
3. Download the dataset from Kaggle.
4. Configure the dataset path in the notebook.
5. Open the Jupyter Notebook.
6. Execute the cells sequentially.

### Project Documentation
The complete assignment report is available in:
`Lab_Assignment_02_Taxi_Fare_Prediction_Report.pdf`


### Acknowledgement
This project was completed as part of Lab Assignment 02, applying concepts of statistics, machine learning, and deep learning to a real-world regression problem.

Dataset Source: Kaggle – New York City Taxi Fare Prediction.
