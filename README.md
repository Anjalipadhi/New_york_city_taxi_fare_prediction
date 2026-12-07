# New York City Taxi Fare Prediction

**Lab Assignment 02 — Statistics / Machine Learning**

An end-to-end regression project that estimates New York City taxi fares using trip coordinates, pickup time, passenger count, and engineered geographical and temporal features.

## Project workflow

1. Load and inspect a labelled training sample.
2. Perform exploratory data analysis (fare distribution, passenger counts, geography, and pickup-time patterns).
3. Clean invalid fare, passenger, coordinate, and distance records.
4. Engineer Haversine trip distance and temporal/geographical features.
5. Split the labelled data into training, validation, and held-out test sets (70/15/15).
6. Standardize features using a scaler fitted only on the training split.
7. Train a deep feedforward neural network with PyTorch, ReLU, Batch Normalization, Dropout, Adam, and Huber loss.
8. Compare compact hyperparameter configurations using validation loss.
9. Evaluate on the held-out labelled test split.
10. Generate predictions for the separate competition `test.csv`.

## Dataset

The project uses the Kaggle [New York City Taxi Fare Prediction](https://www.kaggle.com/competitions/new-york-city-taxi-fare-prediction) dataset.

The executed run used a 100,000-row labelled sample created from five uploaded training CSV parts (20,000 rows from each part, then shuffled). The cleaned modelling dataset contained 96,313 rows.

The separate competition `test.csv` contains 9,914 records and does not include `fare_amount`. It is used only for generating predictions, not for training or evaluation.

**Dataset files are not included in this repository.** To rerun the notebook, place these files beside the notebook:
- `NYC_Taxi_Fare_Train_Sample_100k.csv`
- `test.csv`

Do not upload the original multi-gigabyte training files to GitHub. Follow Kaggle's dataset access and usage terms.

## Results from the executed run

| Metric | Held-out test result |
|---|---:|
| MAE | $2.0294 |
| MSE | 13.6340 |
| RMSE | $3.6924 |
| R² | 0.8365 |

Split after cleaning:
- Training: 67,419 rows
- Validation: 14,447 rows
- Testing: 14,447 rows

These metrics are calculated using the held-out portion of the labelled training sample. They are **not** metrics on the competition test.csv because that file has no fare labels.

## Model implementation note

The original assignment reference describes a TensorFlow/Keras DNN. This completed, executed notebook uses **PyTorch** because TensorFlow was unavailable in the execution environment. The architecture retains dense layers, ReLU, Batch Normalization, Dropout, Adam optimization, and Huber loss. The report explicitly documents this implementation difference and the compact CPU training configuration.

## Repository structure

```text
.
├── NYC_Taxi_Fare_Prediction_Completed.ipynb
├── NYC_Taxi_Fare_Prediction_Final_Report.pdf
├── nyc_taxi_fare_predictions.csv
├── requirements.txt
└── artifacts/
    ├── taxi_fare_dnn_model.pth
    ├── feature_scaler.joblib
    └── feature_columns.joblib
```

## Run the notebook

1. Install dependencies from `requirements.txt`.
2. Put the two dataset files listed above beside the notebook.
3. Open the notebook in Jupyter or Google Colab.
4. Run all cells from top to bottom.
5. The notebook will create `nyc_taxi_fare_predictions.csv` and save the model/scaler files in `artifacts/`.

## Technologies

Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, PyTorch, Joblib, Jupyter Notebook / Google Colab.

## Author

**Anjali Padhi**  
B.Tech — Computer Science and Engineering (AI & ML)  
Siksha 'O' Anusandhan University
