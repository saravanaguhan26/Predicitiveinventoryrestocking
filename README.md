# Predictive Inventory Restocking System

## Overview
A professional AI/ML web application for predictive inventory management. It generates a realistic synthetic dataset, trains multiple machine learning models, and provides a responsive dashboard for inventory monitoring and restocking recommendations.

## Features
- Synthetic dataset generation with ~6000 records
- Multiple ML models: Decision Tree, Random Forest, Gradient Boosting, Logistic Regression, and XGBoost (if installed)
- Dashboard with analytics cards and charts
- Prediction page with explainable recommendations
- CRUD inventory management and search/filtering
- Reports export to CSV, Excel, PDF
- Prediction history stored in SQLite
- Admin login: admin / admin123

## Installation
1. Create and activate a virtual environment
2. Install requirements:
   pip install -r requirements.txt
3. Run the application:
   python app.py
4. Open http://127.0.0.1:5000/login

## Project Architecture
- app.py: Flask application, routes, dashboard, APIs
- model.py: Machine learning training and prediction service
- dataset_generator.py: Synthetic dataset generation
- templates/: HTML pages
- static/: CSS, JS, images
- data/inventory_dataset.csv: generated dataset
- database.db: SQLite database
- model.pkl: trained model

## Workflow
1. The app checks for the dataset and creates it automatically if missing.
2. The app trains and saves the model automatically if the model file is missing.
3. The dashboard displays inventory insights and analytics.
4. The prediction page uses the trained model to estimate whether restocking is needed.

## Dataset Information
The generated dataset includes fields such as stock levels, sales, lead time, supplier rating, season, promotion, demand trend, storage cost, and expiry days. The target column is Need_Restock.

## Model Information
The application evaluates several classifiers and selects the best performing model, then stores the training metrics and feature importance output.

## Future Scope
- Add email/SMS alerts
- Integrate real ERP or warehouse systems
- Deploy to Azure or cloud hosting
- Add role-based access and audit logs
