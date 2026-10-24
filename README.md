# Sales Forecasting and Trend Analysis

A Python-based project for analyzing historical sales data, identifying business trends, visualizing sales performance, and forecasting future sales.

## 1. Project Features

- Sales data cleaning and preprocessing
- Year-wise, month-wise, product-wise, category-wise, and region-wise sales analysis
- Business insights and sales trend visualizations
- Sales forecasting for the next 12 months
- Model comparison and forecast result exports

## 2. System Requirements

- Operating system: Windows, macOS, or Linux
- Python: A version compatible with the packages in `requirements.txt`
- Git: Required to clone the repository
- VS Code or another terminal/editor (recommended)
- Internet connection for downloading the project and installing dependencies

## 3. Download the Project

Open a terminal and run:

```bash
git clone https://github.com/sakshiraskar82-afk/Sales-Forecasting-and-Trend-Analysis.git
cd Sales-Forecasting-and-Trend-Analysis
```

## 4. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

## 5. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Run the Project

After installing the dependencies, run the project's main application script from the project directory.

**Note:** Confirm the correct launch filename and command before running this step.

## 7. Project Structure

- `dataset/` — sales dataset
- `models/` — saved forecasting model
- `outputs/` — generated charts, forecasts, and analysis results
- `main.py` — main Python script
- `app_business_analysis_fixed.py` — business analysis script
- `predict.py` — prediction script
- `requirements.txt` — Python dependencies

## 8. Troubleshooting

- If Python is not recognized, install Python and ensure it is available in your terminal.
- If a module is missing, activate the virtual environment and install the requirements again.
- If the dataset cannot be found, check that the dataset file is present in the expected folder.
- Use the Python version compatible with the installed dependencies.

## 9. Author and Repository

GitHub repository: https://github.com/sakshiraskar82-afk/Sales-Forecasting-and-Trend-Analysis
