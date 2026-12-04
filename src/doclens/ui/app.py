"""DocLens 網頁介面的入口：`streamlit run src/doclens/ui/app.py`。"""

import streamlit as st

st.navigation(
    [
        st.Page("upload.py", title="上傳發票"),
        st.Page("review.py", title="審核"),
        st.Page("review_records.py", title="審核紀錄"),
    ]
).run()
