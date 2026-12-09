"""WS3 - Daily sales forecasting - placeholder page.

To integrate your workstream:
1. Add your output file(s) to FILES in dashboard/common.py.
2. Put the key name below in FILE_KEY.
3. Replace the generic preview with your own tables and charts.
"""

import streamlit as st

from common import FILES, load

st.set_page_config(page_title="WS3 - Daily sales forecasting", layout="wide")
st.title("WS3 - Daily sales forecasting")

FILE_KEY = None  # e.g. "WS3 - forecast"

if FILE_KEY is None or FILE_KEY not in FILES:
    st.info("This workstream is not integrated yet.")
else:
    df = load(FILES[FILE_KEY])
    if df is not None:
        st.caption(f"Preview of {FILE_KEY} ({len(df):,} rows)")
        st.dataframe(df.head(200), hide_index=True, width="stretch")
