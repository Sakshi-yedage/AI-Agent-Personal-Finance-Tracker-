import streamlit as st
import joblib
import pandas as pd
import os

clf = joblib.load("models/expense_clf.joblib")

FILE_PATH = "user_expenses.csv"

st.title("💰 Personal Finance Tracker - AI Expense Classifier")

# -------------------------------
# 1️⃣ Input Fields
# -------------------------------
description = st.text_input("📝 Expense Description (e.g., riksha, milk, pizza)")
amount = st.number_input("💵 Amount (₹)", min_value=1.0, step=1.0)
date = st.date_input("📅 Date")

# -------------------------------
# 2️⃣ Add Expense Logic
# -------------------------------
if st.button("➕ Add Expense"):
    if description.strip() == "":
        st.error("Please enter an expense description.")
    else:
        # Predict category
        new_data = pd.DataFrame([{'description': description}])
        category = clf.predict(new_data)[0]

        # Create a row
        row = {
            "date": str(date),
            "description": description,
            "amount": amount,
            "category": category
        }

        # Save entry
        if os.path.exists(FILE_PATH):
            df = pd.read_csv(FILE_PATH)
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row])

        df.to_csv(FILE_PATH, index=False)

        st.success(f"Expense Added Successfully! Category: **{category}**")
        st.info("Your data is saved in *user_expenses.csv*")

# -------------------------------
# 3️⃣ Show All Expenses (Table)
# -------------------------------
st.subheader("📊 Your Saved Expenses")

if os.path.exists(FILE_PATH):
    df = pd.read_csv(FILE_PATH)

    # Display table
    st.dataframe(df, use_container_width=True)

else:
    st.info("No expenses added yet.")
