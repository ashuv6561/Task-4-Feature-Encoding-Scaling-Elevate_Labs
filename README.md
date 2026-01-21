# Task-4-Feature-Encoding-Scaling-Elevate_Labs

# 📊 Adult Income Dataset Preprocessing

## 🔍 Overview
This project demonstrates **data preprocessing techniques** on the Adult Income Dataset [(archive.ics.uci.edu in Bing)](https://www.bing.com/search?q="https%3A%2F%2Farchive.ics.uci.edu%2Fml%2Fdatasets%2Fadult"), a widely used dataset for classification tasks (predicting whether an individual earns more than \$50K per year).  

The workflow covers:
- Identifying categorical and numerical features  
- Applying **Label Encoding** and **One-Hot Encoding**  
- Scaling numerical features with **StandardScaler**  
- Comparing dataset readiness before and after scaling  
- Explaining the impact of scaling on ML algorithms  
- Saving the processed dataset for future modeling  

---

## 🛠 Tools & Libraries
- **Python**: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn  
- **Alternative Visualization**: Tableau Public  

---

## 📂 Dataset
- Source: UCI Machine Learning Repository [(archive.ics.uci.edu in Bing)](https://www.bing.com/search?q="https%3A%2F%2Farchive.ics.uci.edu%2Fml%2Fmachine-learning-databases%2Fadult%2Fadult.data")  
- Features: 14 attributes (age, workclass, education, occupation, etc.)  
- Target: `income` (<=50K or >50K)  

---

## ⚙️ Steps Implemented
1. **Load Dataset**  
   ```python
   import pandas as pd
   url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
   columns = ["age","workclass","fnlwgt","education","education-num","marital-status",
              "occupation","relationship","race","sex","capital-gain","capital-loss",
              "hours-per-week","native-country","income"]
   df = pd.read_csv(url, header=None, names=columns, na_values=" ?")
   ```

2. **Handle Missing Values**  
   ```python
   df = df.dropna()
   ```

3. **Encoding**  
   - Label Encoding for ordered categories (`education`)  
   - One-Hot Encoding for unordered categories (`workclass`, `occupation`, etc.)  

4. **Scaling Numerical Features**  
   ```python
   from sklearn.preprocessing import StandardScaler
   scaler = StandardScaler()
   num_features = ["age","fnlwgt","education-num","capital-gain","capital-loss","hours-per-week"]
   df[num_features] = scaler.fit_transform(df[num_features])
   ```

5. **Visualization**  
   Compare distributions before and after scaling using Seaborn/Matplotlib.  

6. **Save Processed Dataset**  
   ```python
   df.to_csv("adult_income_processed.csv", index=False)
   ```

---

## 📈 Impact of Scaling
- **Sensitive algorithms** (Logistic Regression, SVM, KNN, Neural Networks) → scaling improves convergence and accuracy.  
- **Tree-based models** (Decision Trees, Random Forest, XGBoost) → scaling has little effect.  

---

## 🚀 How to Run
1. Clone the repository:  
   ```bash
   git clone https://github.com/your-username/adult-income-preprocessing.git
   cd adult-income-preprocessing
   ```
2. Install dependencies:  
   ```bash
   pip install -r requirements.txt
   ```
3. Run the script:  
   ```bash
   python preprocess.py
   ```

---

## 📊 Tableau Public (Optional)
For visualization-first workflows, you can import the dataset into **Tableau Public** and:  
- Create calculated fields for encoding  
- Use bins for numerical scaling  
- Visualize distributions and relationships interactively  

---

## 📌 Future Work
- Train ML models (Logistic Regression, Random Forest, SVM)  
- Compare performance before vs after scaling  
- Deploy dashboards with Tableau or Power BI  


