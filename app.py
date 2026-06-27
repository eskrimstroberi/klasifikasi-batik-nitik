import streamlit as st
from shared import GLOBAL_CSS, render_nav_bar, render_footer

st.set_page_config(
    page_title="Klasifikasi Batik Nitik",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="collapsed"
)

if "page" not in st.session_state:
    st.session_state.page = "klasifikasi"

st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

render_nav_bar(st.session_state.page)

if st.session_state.page == "klasifikasi":
    from pages.klasifikasi import render
elif st.session_state.page == "performa":
    from pages.performa import render

render()

render_footer()
