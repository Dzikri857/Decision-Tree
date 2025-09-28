# Troubleshooting Guide for Python 3.12

## Common Installation Issues

### Problem: `distutils` module not found
This error occurs because Python 3.12 removed the `distutils` module from the standard library.

### Solutions:

#### Option 1: Use Updated Requirements
\`\`\`bash
pip install -r requirements.txt
\`\`\`

#### Option 2: Manual Installation
\`\`\`bash
pip install --upgrade pip setuptools wheel
pip install streamlit>=1.32.0
pip install pandas>=2.2.0
pip install numpy>=1.26.0
pip install scikit-learn>=1.4.0
pip install matplotlib>=3.8.0
pip install seaborn>=0.13.0
pip install openpyxl>=3.1.2
\`\`\`

#### Option 3: Use Alternative Script
\`\`\`bash
python alternative_install.py
\`\`\`

#### Option 4: Create Virtual Environment
\`\`\`bash
python -m venv decision_tree_env
# On Windows:
decision_tree_env\Scripts\activate
# On macOS/Linux:
source decision_tree_env/bin/activate

pip install --upgrade pip setuptools
pip install -r requirements.txt
\`\`\`

### Running the Application
After successful installation:
\`\`\`bash
streamlit run app.py
\`\`\`

### If Issues Persist
1. Update pip: `python -m pip install --upgrade pip`
2. Install setuptools: `pip install --upgrade setuptools>=69.0.0`
3. Try installing packages one by one to identify problematic packages
4. Consider using Python 3.11 if Python 3.12 continues to cause issues

### System Requirements
- Python 3.8 - 3.12
- pip >= 21.0
- setuptools >= 69.0.0 (for Python 3.12)
