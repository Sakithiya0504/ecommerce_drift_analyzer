**📊 Consumer Behavior Drift Analyzer for E-Commerce**

A Flask-based Decision Support Analytics System designed to detect, explain, and predict changes in customer purchasing behavior over time using transactional e-commerce data.

**🚀 Project Overview**

Traditional analytics systems focus on static customer segmentation, which fails to capture how behavior evolves.

This project introduces a time-aware analytical pipeline that follows a structured flow:

Detect → Explain → Decide → Predict

The system enables businesses to:

* Detect behavioral changes across time periods
* Identify root causes of customer drift
* Generate actionable business strategies
* Predict future behavioral trends
  
**🎯 Key Features**
**🔍 Detect**
* Customer segmentation using RFM (Recency, Frequency, Monetary)
* Behavioral drift detection between baseline vs current periods
* Drift score calculation (quantifies behavior change)
**🧠 Explain**
* Root cause analysis using RFM factor changes
* Segment redistribution tracking
* Identification of behavioral deterioration (inactivity, low engagement, reduced spending)
**🧩 Decide**
* Priority scoring (Critical / High / Moderate / Low)
* Rule-based strategy recommendation system
* Counterfactual (what-if) simulation for business actions
**📈 Predict**
* Behavioral drift timeline tracking
* Trend-based forecasting of future drift
* Early warning system (rising risk detection)

**🧱 System Architecture**
The system is built as a modular analytics pipeline:

* Data Ingestion & Preprocessing
* Behavioral Feature Engineering & Segmentation
* Drift Detection & Root Cause Analysis
* Risk Evaluation & Decision Intelligence
* Temporal Analysis & Predictive Monitoring
* Visualization, Insights & Reporting
**🛠️ Tech Stack:**
**Backend**
  Python
  Flask
**Data Processing**
  Pandas
  NumPy
**Machine Learning**
  Scikit-learn (KMeans, StandardScaler)
**Visualization**
  Chart.js
**Frontend**
  HTML, CSS, Bootstrap
  Jinja2 Templates
**Database**
  SQLite (default)
  Optional: MySQL (for deployment)
**Testing**
  pytest
  coverage
**Reporting**
  ReportLab (PDF generation)
**📂 Project Structure**
project/
│
├── app.py
├── database.db
├── uploads/
├── processed/
│
├── templates/
│   ├── base.html
│   ├── login.html
│   ├── register.html
│   ├── upload.html
│   ├── dashboard_overview.html
│   ├── dashboard_drift.html
│   ├── dashboard_strategy.html
│   ├── dashboard_products.html
│   ├── dashboard_timeline.html
│   ├── dashboard_model.html
│   └── error.html
│
├── static/
│
├── tests/
│   ├── test_cleaning.py
│   ├── test_drift.py
│   ├── test_forecast.py
│   ├── test_routes.py
│   ├── test_segmentation.py
│   └── test_validation_cases.py
│
├── strategy_library.py
├── report_generator.py
└── README.md

**📊 Dataset Requirements**
**Required Columns**
  Customer ID
  Invoice
  InvoiceDate
  Quantity
  Price
Optional
  StockCode
  Description
Derived Field
  TotalPrice = Quantity × Price
  
**⚙️ Core Methodology**
1. Data Preprocessing
* Remove invalid/missing records
* Clean product descriptions
* Convert dates to structured format
2. RFM Feature Engineering
* Recency → Days since last purchase
* Frequency → Number of transactions
* Monetary → Total spending
3. Customer Segmentation
* Log transformation + StandardScaler
* K-Means clustering
* Elbow method for optimal K
4. Drift Detection
* Compare segment distribution (T1 vs T2)
* Drift Score:
    Drift = sum(|segment % change|) / 2
5. Root Cause Analysis
* Analyze RFM changes per segment
* Identify behavior deterioration patterns
6. Strategy Recommendation
* Rule-based simulation system
* Ranked strategy output per segment
7. Forecasting
* Linear trend model
* Future drift prediction
**📈 Outputs**
  Dashboard
  Segment distribution
  Drift score
  Root cause analysis
  Strategy recommendations
  Product insights
  Timeline & forecast
**CSV Outputs**
  kmeans_segments.csv
  drift_report.csv
  priority_segments.csv
  strategy_simulation.csv
  drift_timeline.csv
**PDF Report**
  Business-ready summary of insights

**🧪 Testing**
The project includes 18+ test cases using pytest.

  Testing Coverage
  Data validation & cleaning
  RFM calculation
  Segmentation logic
  Drift detection
  Forecasting
  Route handling
  
**⚠️ Limitations**
* Forecasting uses a simple linear model (not advanced AI)
* Performance may degrade for very large datasets
* Real-time streaming is not implemented
* Deployment may require optimization for heavy workloads
  
**🔮 Future Enhancements**
* Real-time data streaming (Kafka / APIs)
* Advanced ML models for prediction
* Cloud deployment optimization
* Automated strategy learning using AI
* Scalable microservices architecture

🧠 Key Learning Outcomes
* Time-based behavioral analytics
* Customer segmentation with ML
* Drift detection and explainability
* Decision-support system design
* Full-stack data application using Flask
