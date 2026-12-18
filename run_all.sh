set -e
mkdir -p data/raw data/processed outputs/tables outputs/figures outputs/models
python _01_Data.py --step build
python _02_Statistics.py
python _04_Train.py
python _04_Train.py --tune
python _05_Evaluate.py
python _06_Compare.py
python -c "import platform; print('Python', platform.python_version())" > outputs/tables/environment.txt
pip freeze >> outputs/tables/environment.txt
echo "Finished. Library versions saved to outputs/tables/environment.txt"