# MindMetrics AI
### Explainable Student Stress Level Prediction Using Machine Learning

MindMetrics AI is a Machine Learning-based project designed to analyze academic, psychological, and lifestyle indicators to predict student stress levels.

The project combines predictive analytics with Explainable AI (XAI) to make model predictions more interpretable and understandable.

## 🎯 Problem Statement

Student stress is influenced by several academic, psychological, and lifestyle-related factors. Identifying these patterns can help create awareness and support better understanding of student well-being.

MindMetrics AI explores how Machine Learning can be used to classify student stress levels based on relevant indicators.

## 💡 Proposed Solution

The system uses Machine Learning classification techniques to predict three stress categories:

- Low Stress
- Medium Stress
- High Stress

It also incorporates Explainable AI techniques to understand the influence of different input features on model predictions.

## ✨ Key Features

- Student stress level prediction
- Data preprocessing and validation
- Exploratory Data Analysis (EDA)
- Comparative Machine Learning model evaluation
- Explainable AI using SHAP
- Feature importance analysis
- Interactive web-based interface
- Model evaluation and performance analysis

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas & NumPy | Data processing |
| Scikit-learn | Machine Learning |
| Streamlit | Web application |
| SHAP | Model explainability |
| Matplotlib | Data visualization |
| Git & GitHub | Version control and collaboration |

## 🤖 Machine Learning Approach

The project follows a structured Machine Learning workflow:

1. Dataset inspection and validation
2. Exploratory Data Analysis
3. Data preprocessing
4. Train-test splitting
5. Model comparison
6. Model selection and evaluation
7. Explainability analysis

Classification models explored include Logistic Regression, Gaussian Naive Bayes, Support Vector Classifier, and Multi-Layer Perceptron.

## 🔍 Explainable AI

SHAP (SHapley Additive exPlanations) is used to interpret model behaviour and analyze feature contributions.

This helps make predictions more transparent by showing which input indicators influence the model's output.

## 📊 Dataset Information

The project uses a student stress dataset containing 1,100 records, 20 input features, and one target variable.

**Target Variable:** `stress_level`

The target represents three categories: Low, Medium, and High stress.

## 🚀 Installation and Execution

1. Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
```

2. Navigate to the project directory:

```bash
cd MindMetrics_AI
```

3. Create a virtual environment:

```bash
python -m venv .venv
```

4. Activate the environment (Windows):

```powershell
.venv\Scripts\Activate.ps1
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Run the application:

```bash
streamlit run app.py
```

## 📸 Project Screenshots

### 1. Opening Page
![Opening Page](OpeningPage.png)

### 2. Student Stress Prediction
![Student Prediction](studentPrediction.png)

### 3. Model Performance
![Model Performance](ModelPerformance.png)

### 4. Explainable AI - SHAP Analysis
![SHAP Analysis](analysis.png)

## 👩‍💻 Project Team

**Ishita Mehra**  
**Kratika Ojha**

Developed as a collaborative academic Machine Learning project.

## 🔮 Future Scope

- Integration of additional student-related indicators
- Further improvement in model generalization
- Enhanced interactive visualizations
- More personalized and interpretable insights
- Deployment improvements

## ⚠️ Disclaimer

MindMetrics AI is an educational Machine Learning project. Its predictions are not clinical diagnoses or a substitute for professional mental health assessment.

---

⭐ If you find this project interesting, consider exploring the repository and sharing your feedback.
