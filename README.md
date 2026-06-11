# Telecom AI Project

🔴 Live Demo: https://telecom-ai-chatbot-project.onrender.com/

A Flask-based telecom incident exploration platform that helps users search, filter, compare, summarize, and predict restoration time from incident records through a clean web interface.

The project turns a raw telecom incident dataset into a practical operations dashboard. Instead of scanning a large CSV manually, the user can interact with the data through three main modules:

- **Search**
- **Chatbot**
- **ETA Prediction**

---

## Data Disclaimer

This project uses a synthetic (demo) telecom incident dataset for demonstration purposes.

- No real operational or customer data is included
- All TT numbers, SCRIDs, clients, and incidents are artificially generated or anonymized
- The dataset structure reflects real telecom incident workflows
- Values are not based on any real-world system or organization
- The dataset is used solely to demonstrate search, analytics, chatbot, and ETA prediction features

## What this project does

This application loads a telecom incident dataset and exposes it through three major user experiences.

### 1) Search Console
The search page is designed for structured data exploration. Users can:

- Search by any field
- Look up a ticket by **TT No** or **SCRID**
- Filter records using operators such as:
  - contains
  - equals
  - starts with
  - ends with
  - greater than
  - greater than or equal
  - less than
  - less than or equal
- Sort results by any field
- Limit the number of results
- Group data and calculate:
  - COUNT
  - SUM
  - MEAN
  - MEDIAN
  - MIN
  - MAX
- Run district-wise MTTR analysis

### 2) Chatbot
The chatbot page allows natural-language questions about the dataset. It can answer questions such as:

- What is the main root cause?
- What is root cause layer 1?
- Which region has the most incidents?
- Which service type is most affected?
- Which areas need improvement?
- What future risk areas should be monitored?
- How does downtime compare across regions or clients?
- Which tickets take the most time to close?

The chatbot is designed to understand slightly different phrasings of the same question, even when the grammar is not perfect.

### 3) ETA Prediction
The ETA module estimates **actual restoration time** from ticket features.

Users can enter details such as:

- Severity
- Client Type
- Client Name
- Service Type
- From Region
- To Region
- Fault Layer 1 / 2 / 3
- Ring/Chain
- TT Open Through
- Capacity
- System Date & Time

The model then predicts:

- Estimated restoration time in hours
- A likely range
- Model error estimate (MAE)

This is useful when the user wants a quick repair-time estimate based on similar historical tickets.

---

## Main features

### Sidebar navigation
The interface contains two main sections:

- **Search**
- **Chatbot**

This keeps the application simple and easy to navigate.

### TT No / SCRID lookup
- **TT No** is treated as the primary unique ticket identifier.
- **SCRID** is also supported for lookup.
- If SCRID values repeat, the lookup returns all matching rows.

### Advanced search
Users can search by any field in the dataset and choose how matching should work.

Supported operators:

- Contains
- Equals
- Starts With
- Ends With
- Greater Than
- Greater Than or Equal
- Less Than
- Less Than or Equal

### Aggregation
The aggregation module works like SQL-style grouping.

Users can select:

- a group field
- an aggregate function
- an aggregate field

Supported functions:

- COUNT
- SUM
- MEAN
- MEDIAN
- MIN
- MAX

Notes:

- `COUNT(field)` counts non-null values in the selected field.
- `COUNT(*)` is used when the aggregate field is empty.

### MTTR analysis
This feature calculates repair performance by district or region and displays:

- Ticket count
- Total MTTR hours
- Average MTTR hours
- Median MTTR hours
- Maximum MTTR hours

### ETA prediction
This feature predicts actual restoration time using ticket attributes and historical patterns. It helps estimate how long a similar incident may take to restore.

---

## Dataset assumptions

The project is built around a telecom incident dataset with columns such as:

- TT No
- SCRID
- Severity
- Client Name
- Client Type
- Service Type
- From Region
- To Region
- Fault Layer 1 / 2 / 3
- Total Fault Duration
- Restoration Date & Time
- System Date&Time
- TT Status
- Primary Root Cause
- Primary Root Cause Dept
- Team Attended

The app automatically tries to detect important columns and prepare the data for search, analytics, chatbot responses, and ETA prediction.

---

## How the chatbot understands questions

The chatbot is not just matching one exact sentence.

It uses a tokenizer-based intent system so it can understand questions in different forms.

Examples:

- **“root cause”** → returns primary root cause
- **“root cause layer 1”** → returns layer 1 root cause
- **“compare downtime between regions”** → compares regions
- **“which client has the most incidents?”** → returns top client
- **“what are the future risks?”** → returns risk-oriented analysis
- **“what areas need improvement?”** → returns weak-zone analysis

This makes the chatbot flexible even if the user writes questions in a slightly different way.

---

## Project structure

A typical structure looks like this:

```text
telecom_ai_chatbot_project/
│
├── app.py
├── search_engine.py
├── chatbot_engine.py
├── eta_predictor.py
├── cleaned_telecom_dataset.csv
├── requirements.txt
│
├── templates/
│   ├── base.html
│   ├── search.html
│   └── chatbot.html
│
├── static/
│   ├── css/
│   │   └── styles.css
│   └── js/
│       └── chatbot.js
│
└── README.md
```

---

## How to run

### 1) Place the dataset
Put the following file in the project root:

```text
cleaned_telecom_dataset.csv
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

### 3) Run the app

```bash
python app.py
```

### 4) Open in browser
The application usually runs at:

```text
http://127.0.0.1:5000
```

---

## Example search use cases

### Quick lookup
- Enter a **TT No** to get the exact ticket record
- Enter a **SCRID** to find all matching rows

### Advanced filtering
Examples:

- Find all incidents where **Severity = High**
- Search tickets where **Client Name contains Teletalk**
- Filter records where **Total Fault Duration > 5**
- Sort results by **Restoration Date & Time**

### Aggregation
Examples:

- Count incidents by **Primary Root Cause**
- Sum **Total Fault Duration** by **From Region**
- Mean downtime by **Service Type**
- Median MTTR by **District**

### MTTR analysis
Examples:

- Compare district-wise repair performance
- Find which district has the highest average repair time
- Identify regions with the slowest restoration

---

## Example chatbot questions

You can ask things like:

- What is the main root cause?
- What is root cause layer 1?
- Which region has the most incidents?
- Compare downtime between regions.
- Compare downtime between clients.
- Which service type is most unstable?
- Which areas need improvement?
- What future risks can you predict?
- Provide overall summary of the dataset.
- Which tickets take the most time to close?

---

## Example ETA prediction use cases

- Estimate restoration time for a new ticket
- Compare likely repair time across regions
- Identify tickets with high expected downtime
- Show a likely range and MAE-based confidence band

---

## Privacy note

This project is intended for analysis and demonstration purposes.

To protect sensitive operational data:

- Do not commit real CSV files to public repositories
- Keep environment files and model artifacts private
- Use anonymized or sample data for screenshots, demos, or LinkedIn posts
- Use `.gitignore` to exclude dataset files, model files, and local environment files

---

## Recommended `.gitignore`

```gitignore
# Python
__pycache__/
*.py[cod]

# Virtual environment
venv/
.env/
.venv/

# Dataset
*.csv
*.xlsx
*.xls
*.parquet

# Models
*.pkl
*.joblib
*.pickle
models/

# Jupyter
.ipynb_checkpoints/

# OS / IDE
.DS_Store
Thumbs.db
.vscode/
.idea/
```

---

## Technologies used

- Python
- Flask
- Pandas
- NumPy
- HTML
- CSS
- JavaScript
- Chart.js
- Machine Learning for ETA prediction

---

## Final note

This project combines:

- structured search
- natural-language chatbot
- summary analytics
- comparison insights
- MTTR reporting
- ETA prediction

into one easy-to-use telecom incident dashboard.

It is meant to help users quickly understand:

- what is happening
- where it is happening
- why it is happening
- how long it takes to recover
- which areas need attention first
- how long a new incident may take to restore
