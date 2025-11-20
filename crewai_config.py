"""
Minimal CrewAI example: define a crew that could produce monthly reports.
This file acts as a template. Adjust according to your CrewAI version.
"""
from crewai import Crew, Agent  # pseudo-import; follow your installed CrewAI package

# NOTE: imports and API notional — follow your CrewAI docs/quickstart.
# See CrewAI docs for exact APIs and how to register LLMs/keys. :contentReference[oaicite:7]{index=7}

def make_finance_crew():
    # create agents: ingest, classify, anomaly_detector, lmm_advisor
    ingest = Agent("ingest", lambda inputs: {"transactions": "loaded"})
    classify = Agent("classify", lambda inputs: {"categories": "predicted"})
    anomaly = Agent("anomaly", lambda inputs: {"anomalies": "found"})
    advisor = Agent("advisor", lambda inputs: {"advice": "generated via Gemini"})

    crew = Crew("personal-finance-crew", agents=[ingest, classify, anomaly, advisor])
    return crew

if __name__ == "__main__":
    c = make_finance_crew()
    # how to run depends on your CrewAI runtime
    print("Crew prepared — check CrewAI docs to deploy/run locally.")
