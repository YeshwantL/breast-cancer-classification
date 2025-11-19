# 🩺 Breast Cancer Classification using Logistic Regression

This project builds a **machine learning model** using **Logistic Regression** to classify tumors as **Malignant (M)** or **Benign (B)** using the **Breast Cancer Wisconsin Dataset**.

The model is trained, evaluated, and then saved for future use.

---

## 📌 Features

* Loads and preprocesses the breast cancer dataset (`data.csv`)
* Handles missing values:

  * Drops fully empty columns
  * Removes rows containing null values
* Converts diagnosis labels:

  * **M → 1 (Malignant)**
  * **B → 0 (Benign)**
* Splits the data into **training** and **testing sets**
* Trains a **Logistic Regression** model
* Evaluates accuracy on the test set
* Saves the model as a **.pkl** file using joblib

---

## 📂 Dataset Requirements

Your `data.csv` file must contain at least these columns:

```
id
diagnosis
(Other numerical features)
```

Diagnosis values must be either **M** (Malignant) or **B** (Benign).

---

## 🧠 How the Code Works

1. **Load Dataset:**
   Reads `data.csv` using pandas.

2. **Clean Data:**

   * Drops columns that are fully empty.
   * Drops rows with any missing values.

3. **Label Encoding:**
   Converts tumor diagnosis:

   ```python
   df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
   ```

4. **Feature Selection:**
   Removes `id` and `diagnosis` columns; the remaining columns are used as inputs.

5. **Train-Test Split:**

   ```python
   train_test_split(X, y, test_size=0.2, random_state=42)
   ```

6. **Model Training:**
   Fits a Logistic Regression model:

   ```python
   model.fit(X_train, y_train)
   ```

7. **Model Evaluation:**
   Prints accuracy:

   ```
   Accuracy: 0.95
   ```

8. **Save Model:**
   Stores the trained model:

   ```python
   joblib.dump(model, 'logistic_regression_model.pkl')
   ```

---

## ▶️ How to Run

### 1. Install Dependencies

```bash
pip install pandas numpy scikit-learn joblib
```

### 2. Place `data.csv` in the same folder as your script.

### 3. Run the Python script:

```bash
python breast_cancer_classifier.py
```

### 4. Output Example

```
Accuracy: 0.96
```

### 5. Saved Model

A file named `logistic_regression_model.pkl` will appear in your directory.

---

## 🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Joblib

---

## 🚀 Future Improvements

* Add feature scaling (StandardScaler)
* Hyperparameter tuning (GridSearchCV)
* Add visualization of feature importance
* Build a web interface using Flask/FastAPI
* Deploy model as an API

---

