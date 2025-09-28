import subprocess
import sys

def install_packages():
    """Alternative installation method for Python 3.12 compatibility"""
    
    packages = [
        "streamlit>=1.32.0",
        "pandas>=2.2.0", 
        "numpy>=1.26.0",
        "scikit-learn>=1.4.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "openpyxl>=3.1.2"
    ]
    
    print("Installing packages for Python 3.12 compatibility...")
    
    for package in packages:
        try:
            print(f"Installing {package}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"✅ Successfully installed {package}")
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install {package}: {e}")
            
    print("Installation complete!")

if __name__ == "__main__":
    install_packages()
