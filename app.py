import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import io
import base64

# Set page config
st.set_page_config(
    page_title="Decision Tree Analysis",
    page_icon="🌳",
    layout="wide"
)

# Title
st.title("🌳 Decision Tree Analysis Dashboard")
st.markdown("---")

# Sidebar for navigation
st.sidebar.title("Navigation")
sections = [
    "1. Import Library & Data",
    "2. Display Data",
    "3. Grouping",
    "4. Training & Testing",
    "5. Decision Tree",
    "6. Prediction Accuracy",
    "7. Classification Report",
    "8. Visualization",
    "9. Prediction Input"
]

selected_section = st.sidebar.selectbox("Select Section", sections)

# Initialize session state
if 'data' not in st.session_state:
    st.session_state.data = None
if 'model' not in st.session_state:
    st.session_state.model = None
if 'X_train' not in st.session_state:
    st.session_state.X_train = None
if 'X_test' not in st.session_state:
    st.session_state.X_test = None
if 'y_train' not in st.session_state:
    st.session_state.y_train = None
if 'y_test' not in st.session_state:
    st.session_state.y_test = None
if 'label_encoders' not in st.session_state:
    st.session_state.label_encoders = {}

# Section 1: Import Library & Data
if selected_section == "1. Import Library & Data":
    st.header("1. Import Library & Data")
    
    st.subheader("Libraries Used:")
    st.code("""
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
    """, language='python')
    
    st.subheader("Upload Dataset")
    uploaded_file = st.file_uploader("Choose BlaBla.xlsx file", type=['xlsx', 'csv'])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.xlsx'):
                df = pd.read_excel(uploaded_file)
            else:
                df = pd.read_csv(uploaded_file)
            
            st.session_state.data = df
            st.success("✅ Data loaded successfully!")
            st.write(f"Dataset shape: {df.shape}")
            
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")
    
    # Sample data creation if no file uploaded
    if st.session_state.data is None:
        if st.button("Use Sample Data"):
            # Create sample data based on the image structure
            np.random.seed(42)
            sample_data = {
                'UMUR_TAHUN': np.random.randint(18, 65, 100),
                'PENDIDIKAN': np.random.choice(['SD', 'SMP', 'SMA', 'S1', 'S2'], 100),
                'PEKERJAAN': np.random.choice(['Pegawai', 'Wiraswasta', 'Mahasiswa', 'Ibu Rumah Tangga'], 100),
                'PENGHASILAN': np.random.choice(['Rendah', 'Sedang', 'Tinggi'], 100),
                'STATUS_KREDIT': np.random.choice(['Baik', 'Buruk'], 100)
            }
            st.session_state.data = pd.DataFrame(sample_data)
            st.success("✅ Sample data created!")

# Section 2: Display Data
elif selected_section == "2. Display Data":
    st.header("2. Display All Data")
    
    if st.session_state.data is not None:
        df = st.session_state.data
        
        st.subheader("Dataset Overview")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Rows", df.shape[0])
        with col2:
            st.metric("Total Columns", df.shape[1])
        with col3:
            st.metric("Missing Values", df.isnull().sum().sum())
        
        st.subheader("Data Preview")
        st.dataframe(df)
        
        st.subheader("Data Info")
        buffer = io.StringIO()
        df.info(buf=buffer)
        s = buffer.getvalue()
        st.text(s)
        
        st.subheader("Statistical Summary")
        st.write(df.describe(include='all'))
        
    else:
        st.warning("⚠️ Please upload data first in Section 1")

# Section 3: Grouping
elif selected_section == "3. Grouping":
    st.header("3. Grouping Analysis")
    
    if st.session_state.data is not None:
        df = st.session_state.data
        
        st.subheader("Data Grouping by Categories")
        
        # Select columns for grouping
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
        
        if categorical_cols:
            selected_col = st.selectbox("Select column for grouping", categorical_cols)
            
            if selected_col:
                grouping_result = df[selected_col].value_counts()
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Count Table")
                    st.write(grouping_result)
                
                with col2:
                    st.subheader("Distribution Chart")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    grouping_result.plot(kind='bar', ax=ax)
                    plt.title(f'Distribution of {selected_col}')
                    plt.xticks(rotation=45)
                    st.pyplot(fig)
        
        # Cross-tabulation if target column exists
        if len(categorical_cols) >= 2:
            st.subheader("Cross-tabulation Analysis")
            col1_select = st.selectbox("Select first column", categorical_cols, key="cross1")
            col2_select = st.selectbox("Select second column", categorical_cols, key="cross2")
            
            if col1_select != col2_select:
                crosstab = pd.crosstab(df[col1_select], df[col2_select])
                st.write(crosstab)
                
                # Heatmap
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.heatmap(crosstab, annot=True, fmt='d', cmap='Blues', ax=ax)
                plt.title(f'Cross-tabulation: {col1_select} vs {col2_select}')
                st.pyplot(fig)
    
    else:
        st.warning("⚠️ Please upload data first in Section 1")

# Section 4: Training & Testing
elif selected_section == "4. Training & Testing":
    st.header("4. Training and Testing Data Split")
    
    if st.session_state.data is not None:
        df = st.session_state.data
        
        st.subheader("Select Features and Target")
        
        # Select target column
        target_col = st.selectbox("Select Target Column", df.columns)
        
        # Select feature columns
        feature_cols = st.multiselect(
            "Select Feature Columns", 
            [col for col in df.columns if col != target_col],
            default=[col for col in df.columns if col != target_col]
        )
        
        if feature_cols and target_col:
            # Prepare data
            X = df[feature_cols].copy()
            y = df[target_col].copy()
            
            # Encode categorical variables
            label_encoders = {}
            for col in X.columns:
                if X[col].dtype == 'object':
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))
                    label_encoders[col] = le
            
            # Encode target if categorical
            if y.dtype == 'object':
                le_target = LabelEncoder()
                y = le_target.fit_transform(y.astype(str))
                label_encoders['target'] = le_target
            
            st.session_state.label_encoders = label_encoders
            
            # Train-test split
            test_size = st.slider("Test Size (%)", 10, 50, 20) / 100
            random_state = st.number_input("Random State", value=42)
            
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size, random_state=random_state
            )
            
            # Store in session state
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
            
            st.subheader("Data Split Results")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Training Features", X_train.shape[0])
            with col2:
                st.metric("Testing Features", X_test.shape[0])
            with col3:
                st.metric("Training Target", len(y_train))
            with col4:
                st.metric("Testing Target", len(y_test))
            
            st.subheader("Training Data Preview")
            st.write("Features (X_train):")
            st.dataframe(X_train.head())
            st.write("Target (y_train):")
            st.write(y_train[:10])
    
    else:
        st.warning("⚠️ Please upload data first in Section 1")

# Section 5: Decision Tree
elif selected_section == "5. Decision Tree":
    st.header("5. Decision Tree Model")
    
    if (st.session_state.X_train is not None and 
        st.session_state.y_train is not None):
        
        st.subheader("Decision Tree Parameters")
        
        col1, col2 = st.columns(2)
        with col1:
            max_depth = st.slider("Max Depth", 1, 20, 5)
            min_samples_split = st.slider("Min Samples Split", 2, 20, 2)
        with col2:
            min_samples_leaf = st.slider("Min Samples Leaf", 1, 20, 1)
            random_state = st.number_input("Random State", value=42, key="dt_random")
        
        if st.button("Train Decision Tree"):
            # Create and train model
            dt_model = DecisionTreeClassifier(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state
            )
            
            dt_model.fit(st.session_state.X_train, st.session_state.y_train)
            st.session_state.model = dt_model
            
            st.success("✅ Decision Tree model trained successfully!")
            
            # Model information
            st.subheader("Model Information")
            st.write(f"Number of features: {dt_model.n_features_in_}")
            st.write(f"Number of classes: {dt_model.n_classes_}")
            st.write(f"Tree depth: {dt_model.get_depth()}")
            st.write(f"Number of leaves: {dt_model.get_n_leaves()}")
    
    else:
        st.warning("⚠️ Please complete Training & Testing section first")

# Section 6: Prediction Accuracy
elif selected_section == "6. Prediction Accuracy":
    st.header("6. Prediction Accuracy")
    
    if (st.session_state.model is not None and 
        st.session_state.X_test is not None):
        
        model = st.session_state.model
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate accuracy
        accuracy = accuracy_score(y_test, y_pred)
        
        st.subheader("Accuracy Results")
        st.metric("Accuracy Score", f"{accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Confusion Matrix
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        st.pyplot(fig)
        
        # Prediction vs Actual
        st.subheader("Prediction vs Actual (First 20 samples)")
        comparison_df = pd.DataFrame({
            'Actual': y_test[:20],
            'Predicted': y_pred[:20],
            'Correct': y_test[:20] == y_pred[:20]
        })
        st.dataframe(comparison_df)
    
    else:
        st.warning("⚠️ Please train the Decision Tree model first")

# Section 7: Classification Report
elif selected_section == "7. Classification Report":
    st.header("7. Classification Report")
    
    if (st.session_state.model is not None and 
        st.session_state.X_test is not None):
        
        model = st.session_state.model
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Classification report
        report = classification_report(y_test, y_pred, output_dict=True)
        
        st.subheader("Classification Report")
        
        # Convert to DataFrame for better display
        report_df = pd.DataFrame(report).transpose()
        st.dataframe(report_df)
        
        # Detailed metrics
        st.subheader("Detailed Metrics")
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Macro Avg Precision", f"{report['macro avg']['precision']:.4f}")
        with col2:
            st.metric("Macro Avg Recall", f"{report['macro avg']['recall']:.4f}")
        with col3:
            st.metric("Macro Avg F1-Score", f"{report['macro avg']['f1-score']:.4f}")
        
        # Visualization of metrics
        st.subheader("Metrics Visualization")
        
        # Extract class-wise metrics (excluding averages)
        classes = [key for key in report.keys() if key not in ['accuracy', 'macro avg', 'weighted avg']]
        
        if classes:
            metrics_data = {
                'Class': classes,
                'Precision': [report[cls]['precision'] for cls in classes],
                'Recall': [report[cls]['recall'] for cls in classes],
                'F1-Score': [report[cls]['f1-score'] for cls in classes]
            }
            
            metrics_df = pd.DataFrame(metrics_data)
            
            fig, ax = plt.subplots(figsize=(10, 6))
            x = np.arange(len(classes))
            width = 0.25
            
            ax.bar(x - width, metrics_df['Precision'], width, label='Precision')
            ax.bar(x, metrics_df['Recall'], width, label='Recall')
            ax.bar(x + width, metrics_df['F1-Score'], width, label='F1-Score')
            
            ax.set_xlabel('Classes')
            ax.set_ylabel('Score')
            ax.set_title('Classification Metrics by Class')
            ax.set_xticks(x)
            ax.set_xticklabels(classes)
            ax.legend()
            
            st.pyplot(fig)
    
    else:
        st.warning("⚠️ Please train the Decision Tree model first")

# Section 8: Visualization
elif selected_section == "8. Visualization":
    st.header("8. Decision Tree Visualization")
    
    if st.session_state.model is not None:
        model = st.session_state.model
        
        st.subheader("Decision Tree Structure")
        
        # Tree visualization parameters
        max_depth_viz = st.slider("Max Depth for Visualization", 1, 10, 3)
        
        # Create visualization
        fig, ax = plt.subplots(figsize=(20, 10))
        
        # Get feature names
        if st.session_state.X_train is not None:
            feature_names = st.session_state.X_train.columns.tolist()
        else:
            feature_names = None
        
        plot_tree(
            model, 
            ax=ax,
            max_depth=max_depth_viz,
            feature_names=feature_names,
            filled=True,
            rounded=True,
            fontsize=10
        )
        
        plt.title("Decision Tree Visualization")
        st.pyplot(fig)
        
        # Feature importance
        if hasattr(model, 'feature_importances_'):
            st.subheader("Feature Importance")
            
            if feature_names:
                importance_df = pd.DataFrame({
                    'Feature': feature_names,
                    'Importance': model.feature_importances_
                }).sort_values('Importance', ascending=False)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.dataframe(importance_df)
                
                with col2:
                    fig, ax = plt.subplots(figsize=(8, 6))
                    importance_df.plot(x='Feature', y='Importance', kind='bar', ax=ax)
                    plt.title('Feature Importance')
                    plt.xticks(rotation=45)
                    plt.tight_layout()
                    st.pyplot(fig)
    
    else:
        st.warning("⚠️ Please train the Decision Tree model first")

# Section 9: Prediction Input
elif selected_section == "9. Prediction Input":
    st.header("9. Classification / Prediction Input")
    
    if (st.session_state.model is not None and 
        st.session_state.X_train is not None):
        
        model = st.session_state.model
        feature_names = st.session_state.X_train.columns.tolist()
        label_encoders = st.session_state.label_encoders
        
        st.subheader("Enter Values for Prediction")
        
        # Create input fields for each feature
        input_data = {}
        
        for feature in feature_names:
            if feature in label_encoders:
                # Categorical feature
                le = label_encoders[feature]
                options = le.classes_.tolist()
                selected_value = st.selectbox(f"Select {feature}", options)
                input_data[feature] = le.transform([selected_value])[0]
            else:
                # Numerical feature
                if st.session_state.data is not None:
                    min_val = float(st.session_state.data[feature].min())
                    max_val = float(st.session_state.data[feature].max())
                    mean_val = float(st.session_state.data[feature].mean())
                    input_data[feature] = st.number_input(
                        f"Enter {feature}", 
                        min_value=min_val, 
                        max_value=max_val, 
                        value=mean_val
                    )
                else:
                    input_data[feature] = st.number_input(f"Enter {feature}", value=0.0)
        
        if st.button("Make Prediction"):
            # Prepare input for prediction
            input_df = pd.DataFrame([input_data])
            
            # Make prediction
            prediction = model.predict(input_df)[0]
            prediction_proba = model.predict_proba(input_df)[0]
            
            # Decode prediction if target was encoded
            if 'target' in label_encoders:
                prediction_label = label_encoders['target'].inverse_transform([prediction])[0]
            else:
                prediction_label = prediction
            
            st.subheader("Prediction Result")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.success(f"Predicted Class: **{prediction_label}**")
                st.write(f"Prediction Value: {prediction}")
            
            with col2:
                st.subheader("Prediction Probabilities")
                if 'target' in label_encoders:
                    classes = label_encoders['target'].classes_
                else:
                    classes = model.classes_
                
                prob_df = pd.DataFrame({
                    'Class': classes,
                    'Probability': prediction_proba
                }).sort_values('Probability', ascending=False)
                
                st.dataframe(prob_df)
            
            # Visualization of probabilities
            fig, ax = plt.subplots(figsize=(8, 6))
            prob_df.plot(x='Class', y='Probability', kind='bar', ax=ax)
            plt.title('Prediction Probabilities')
            plt.xticks(rotation=45)
            plt.ylabel('Probability')
            st.pyplot(fig)
    
    else:
        st.warning("⚠️ Please train the Decision Tree model first")

# Footer
st.markdown("---")
st.markdown("### 🌳 Decision Tree Analysis Dashboard")
st.markdown("Built with Streamlit and Scikit-learn")
