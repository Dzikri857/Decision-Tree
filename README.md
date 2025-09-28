# Decision Tree Analysis Dashboard

A comprehensive Decision Tree analysis application built with Streamlit that provides a complete machine learning workflow from data loading to prediction.

## Features

### 1. Import Library & Data
- Upload Excel (.xlsx) or CSV files
- Sample data generation for testing
- Library imports and setup

### 2. Display All Data
- Dataset overview with metrics
- Data preview and information
- Statistical summary

### 3. Grouping Analysis
- Categorical data grouping
- Distribution visualization
- Cross-tabulation analysis

### 4. Training & Testing
- Feature and target selection
- Automatic categorical encoding
- Train-test split configuration

### 5. Decision Tree Model
- Configurable hyperparameters
- Model training and information
- Tree structure details

### 6. Prediction Accuracy
- Accuracy score calculation
- Confusion matrix visualization
- Prediction vs actual comparison

### 7. Classification Report
- Detailed metrics (Precision, Recall, F1-Score)
- Class-wise performance
- Metrics visualization

### 8. Decision Tree Visualization
- Interactive tree structure display
- Feature importance analysis
- Customizable visualization depth

### 9. Classification/Prediction Input
- Interactive prediction interface
- Real-time input validation
- Probability distribution display

## Installation

1. Install Python 3.7 or higher
2. Install required packages:
   \`\`\`bash
   pip install -r requirements.txt
   \`\`\`

## Usage

1. Run the application:
   \`\`\`bash
   streamlit run app.py
   \`\`\`
   
   Or use the run script:
   \`\`\`bash
   python run.py
   \`\`\`

2. Open your browser and navigate to the provided URL (usually http://localhost:8501)

3. Follow the sections in order:
   - Start with "Import Library & Data" to load your dataset
   - Progress through each section sequentially
   - Use the sidebar navigation to jump between sections

## Dataset Requirements

- Supported formats: Excel (.xlsx), CSV (.csv)
- Should contain both categorical and numerical features
- Target column for classification tasks

## Example Workflow

1. **Load Data**: Upload your BlaBla.xlsx file or use sample data
2. **Explore Data**: View data structure and statistics
3. **Analyze Groups**: Examine categorical distributions
4. **Prepare Data**: Split into training and testing sets
5. **Train Model**: Configure and train Decision Tree
6. **Evaluate**: Check accuracy and classification metrics
7. **Visualize**: View tree structure and feature importance
8. **Predict**: Make predictions on new data

## Technical Details

- **Framework**: Streamlit for web interface
- **ML Library**: Scikit-learn for Decision Tree implementation
- **Visualization**: Matplotlib and Seaborn for charts
- **Data Processing**: Pandas and NumPy for data manipulation

## Features Highlights

- **Interactive UI**: User-friendly interface with real-time updates
- **Comprehensive Analysis**: Complete ML workflow in one application
- **Visualization**: Rich charts and tree visualizations
- **Flexible Input**: Support for various data formats and types
- **Real-time Prediction**: Interactive prediction with probability scores
