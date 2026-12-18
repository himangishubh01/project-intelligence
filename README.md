# Project Intelligence

**[Open the live app](https://project-intelligence-ep9nakpdqcaknxpaicusws.streamlit.app/)**

A student project that reads a software project's files, answers questions about them, predicts risk and budget overruns, and compares two projects side by side.

## What it does
- **Upload:** add any project as a zip file (documents, CSV files and a metrics file).
- **Ask questions:** a simple chatbot that answers using only that project's own files.
- **Overview:** risk prediction, task progress, and timeline and cost checks.
- **Compare X vs Y:** says which project is predicted to be less risky, and why.
- **Overrun forecast:** estimates the chance that a budget overruns by more than 30%.

The live app is hosted on Streamlit Community Cloud and uses a hosted PostgreSQL database. Uploading a project needs a passcode, so only the project owner can add new projects.

## Built with
Python, PostgreSQL, scikit-learn, Streamlit and Plotly.

## Results in short
- The risk model does not beat a simple guess: 68% accuracy against a 69% baseline. The dataset's risk label depends on what happened during each project, so planning data cannot predict it well.
- The overrun forecast has an AUC of 0.72, a modest but real signal.

The full write-up is in the `reports` folder.

## Project structure
- `app.py`: the Streamlit dashboard
- `ingest.py`: loads a project into the database
- `chat.py`: answers questions from a project's files
- `train_model.py`, `train_overrun.py`: train the models
- `compare.py`, `overrun.py`, `health.py`: comparison, forecast and timeline checks
- `sample/`: two made-up test projects, X and Y
- `data/`: the training dataset
- `reports/`: progress report and results workbook

## Run it on your computer
1. Install PostgreSQL and create a database called `project_intel`.
2. Create the tables in that database.
3. Create a virtual environment and install the packages:

       python -m venv venv
       venv\Scripts\activate
       pip install streamlit pandas scikit-learn plotly joblib "psycopg[binary]"

4. Load the training data and train the models:

       python load_training.py
       python train_model.py
       python train_overrun.py

5. Load the sample projects:

       python ingest.py sample\project_x --name "MediTrack (Project X)"
       python ingest.py sample\project_y --name "ShopEase (Project Y)"

6. Start the dashboard:

       streamlit run app.py

Enter your PostgreSQL password in the sidebar.

## Data source
Risk of IT project failure, Mendeley Data, DOI 10.17632/2ghss2d3cb.1, licensed under CC BY 4.0.