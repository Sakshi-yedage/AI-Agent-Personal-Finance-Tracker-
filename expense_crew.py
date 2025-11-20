from crewai import Agent, Task, Crew

# 
# AGENT 1 – Cleans description
# ----------------------------------------------------------
cleaner_agent = Agent(
    role="Expense Description Cleaner",
    goal="Clean and rewrite the expense description clearly.",
    backstory="Expert at rewriting short descriptions without changing meaning.",
    allow_delegation=False
)

# ----------------------------------------------------------
# AGENT 2 – Creates final JSON record
# ----------------------------------------------------------
record_agent = Agent(
    role="Expense Record Generator",
    goal="Prepare a final JSON record with date, amount, category, description.",
    backstory="Expert at structuring financial records cleanly.",
    allow_delegation=False
)

# ----------------------------------------------------------
# TASK 1 – Clean description (Agent 1)
# ----------------------------------------------------------
task_clean = Task(
    description=(
        "Take the user's raw expense description and rewrite it cleanly "
        "without changing the meaning. Keep it short and clear."
    ),
    expected_output="A cleaned, short description (only text).",
    agent=cleaner_agent
)

# ----------------------------------------------------------
# TASK 2 – Validate data (Agent 3)
# ----------------------------------------------------------
task_validate = Task(
    description=(
        "Validate the expense data: ensure amount > 0, description is not empty, date is not in the future. "
        "If invalid, provide reasons. If valid, confirm."
    ),
    expected_output="Validation result: 'Valid' or 'Invalid: [reasons]'.",
    agent=validator_agent
)

# ----------------------------------------------------------
# TASK 3 – Analyze expense (Agent 4)
# ----------------------------------------------------------
task_analyze = Task(
    description=(
        "Based on the category and amount, provide a brief analysis or suggestion, e.g., 'This is a high expense for food, consider cheaper alternatives.'"
    ),
    expected_output="A short analysis or suggestion (text).",
    agent=analyzer_agent
)

# ----------------------------------------------------------
# TASK 4 – Prepare final JSON (Agent 2)
# ----------------------------------------------------------
task_prepare_record = Task(
    description=(
        "Using the cleaned description, date, amount, and category, "
        "create a JSON record. Include the analysis in the record if available. Do NOT create new data. Use only the input fields."
    ),
    expected_output="A JSON object with: date, description, amount, category, analysis.",
    agent=record_agent
)

# ----------------------------------------------------------
# CREW (2 agents → 2 tasks)
# ----------------------------------------------------------
expense_crew = Crew(
    agents=[cleaner_agent, record_agent],
    tasks=[task_clean, task_prepare_record],
    verbose=True
)

# ----------------------------------------------------------
# FUNCTION FOR STREAMLIT
# ----------------------------------------------------------
def process_expense_with_crewai(date, description, amount, category):
    """
    Used inside Streamlit.
    Steps:
      1) ML predicts category
      2) Agent 1 cleans description
      3) Agent 3 validates data
      4) Agent 4 analyzes expense
      5) Agent 2 prepares final JSON record
    """

    inputs = {
        "date": str(date),
        "description": description,
        "amount": str(amount),
        "category": category
    }

    result = expense_crew.kickoff(inputs=inputs)

    return result.raw_output
