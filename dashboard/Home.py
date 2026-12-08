"""Dashboard entry point. Run from the project root: uv run streamlit run dashboard/Home.py"""

import pandas as pd
import streamlit as st

from common import FILES, last_modified

st.set_page_config(page_title="Happy Hours Market - Dashboard", layout="wide")

st.title("Happy Hours Market - Data Mining Dashboard")
st.write(
    "Results of the INFO-H423 project. Use the menu on the left to open each workstream. "
    "All data stays on this computer."
)

st.subheader("Data status")
st.caption("Each page reads the files produced by the Dagster pipeline.")
status = pd.DataFrame(
    {
        "Dataset": list(FILES.keys()),
        "Available": ["yes" if p.exists() else "no" for p in FILES.values()],
        "Last updated": [last_modified(p) for p in FILES.values()],
    }
)
st.dataframe(status, hide_index=True, width="stretch")
