# Customer Feedback Intelligence Agent

## 1. Project Overview

Customer Feedback Intelligence Agent is a production-ready multi-agent AI application that analyzes customer feedback, classifies sentiment, extracts topics, assigns business categories, scores priority, generates recommendations, and creates executive reporting.

The system uses LangGraph to coordinate specialized agents and includes a Streamlit dashboard for upload, filtering, visualization, CSV export, and PDF management reports. It works with OpenAI when `OPENAI_API_KEY` is configured and falls back to deterministic rule-based logic for local demos and tests.

## 2. Architecture

```mermaid
flowchart TD
    A[CSV, Excel, or Manual Feedback] --> B[Feedback Ingestion Agent]
    B --> C[(SQLite)]
    B --> D[LangGraph Workflow State]
    D --> E[Sentiment Analysis Agent]
    E --> F[Topic Extraction Agent]
    F --> G[Issue Categorization Agent]
    G --> H[Priority Scoring Agent]
    H --> I[Recommendation Agent]
    I --> C
    I --> J[Executive Summary Agent]
    J --> K[Streamlit Dashboard]
    C --> K
    K --> L[Plotly Charts]
    K --> M[CSV Export]
    K --> N[PDF Management Report]
```

## 3. Agent Workflow

1. Feedback Ingestion Agent accepts CSV, Excel, or manual text, validates the `feedback` field, cleans text, and stores source records in SQLite.
2. Sentiment Analysis Agent classifies each feedback record as Positive, Neutral, or Negative with confidence and reasoning.
3. Topic Extraction Agent identifies one or more topics such as Staff Behavior, Product Quality, Waiting Time, Pricing, Customer Service, Airport Facilities, Technology, Billing, Security, and Retail.
4. Issue Categorization Agent maps feedback to Operations, Customer Experience, Retail, Security, Facilities, Billing, or Technology.
5. Priority Scoring Agent assigns Critical, High, Medium, or Low priority using sentiment severity and business impact.
6. Recommendation Agent creates specific next steps, owner assignment, and improvement recommendations.
7. Executive Summary Agent summarizes complaints, positive trends, critical issues, and business insights for management.

## 4. Installation Steps

```bash
cd customer-feedback-agent
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

On macOS or Linux, activate with:

```bash
source .venv/bin/activate
```

## 5. Environment Variables

Create `.env` from `.env.example`.

```bash
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o-mini
DATABASE_PATH=data/feedback.db
LOG_LEVEL=INFO
```

`OPENAI_API_KEY` is optional for local testing. Without it, agents use deterministic fallback logic.

## 6. Running Locally

Run the CLI against the sample dataset:

```bash
python main.py --input data/sample_feedback.csv --output reports/analysis_results.csv
```

Run the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

Open the dashboard at [http://localhost:8501](http://localhost:8501).

## 7. Docker Setup

Build the image:

```bash
docker build -t customer-feedback-agent .
```

Run the dashboard:

```bash
docker run --env-file .env -p 8501:8501 customer-feedback-agent
```

## 8. Screenshots Placeholder

Add product screenshots here after running the dashboard:

- File upload page
- Feedback analysis charts
- Executive summary page
- PDF management report download

## 9. Future Improvements

- Add authentication and role-based dashboard views.
- Add FAISS-backed semantic search over historic feedback.
- Add alerting for repeated critical topics.
- Add scheduled ingestion from CRM, ticketing, and survey platforms.
- Add human approval workflows for recommendations.
- Add model evaluation metrics and prompt version tracking.

## 10. Resume Description

Developed a multi-agent AI system using LangGraph, LangChain, OpenAI, and Python to automate customer feedback analysis. Implemented sentiment classification, topic extraction, issue prioritization, recommendation generation, and executive reporting through coordinated AI agents. Built an interactive Streamlit dashboard with automated insights and visualization capabilities for business decision-making.

## Project Structure

```text
customer-feedback-agent/
|-- agents/
|   |-- ingestion_agent.py
|   |-- sentiment_agent.py
|   |-- topic_agent.py
|   |-- category_agent.py
|   |-- priority_agent.py
|   |-- recommendation_agent.py
|   `-- summary_agent.py
|-- graph/
|   `-- workflow.py
|-- database/
|   `-- sqlite_manager.py
|-- dashboard/
|   `-- app.py
|-- reports/
|   `-- report_generator.py
|-- data/
|   `-- sample_feedback.csv
|-- tests/
|-- requirements.txt
|-- .env.example
|-- Dockerfile
|-- README.md
`-- main.py
```
