import streamlit as st

from xpdfsuite_ID11.tabs_framewise import configure_fw, plot_iq_fw, fit_iq_fw, extract_pdf_fw, gr_evolution_fw


# Configure Streamlit page
st.set_page_config(
    page_title="PDF Peak Monitoring (framewise): ID11 pipeline",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("PDF peak monitoring (frame by frame): ID11 pipeline")


# Add CSS to style tab labels and reduce content font size
st.markdown("""
    <style>
        button[data-baseweb="tab"] {
            font-size: 16px !important;
            padding: 12px 24px !important;
        }
        .stTabs [data-baseweb="tab-list"] button {
            font-size: 16px;
        }
        /* Reduce font size in tab content */
        .stTabs [role="tabpanel"] {
            font-size: 13px;
        }
        /* Reduce markdown and other text */
        [role="tabpanel"] p {
            font-size: 13px !important;
        }
        /* Reduce heading sizes */
        [role="tabpanel"] h2 {
            font-size: 18px !important;
            margin-top: 1rem !important;
            margin-bottom: 0.5rem !important;
        }
        [role="tabpanel"] h3 {
            font-size: 15px !important;
            margin-top: 0.8rem !important;
            margin-bottom: 0.4rem !important;
        }
    </style>
    """, unsafe_allow_html=True)

# Add stop button in sidebar
st.sidebar.markdown("---")

if st.sidebar.button("🔄 Réinitialiser la session",type="secondary"):
    st.session_state.clear()
    st.rerun()

#if st.sidebar.button("🛑 Stop App", type="secondary"):
#    st.success("👋 Thanks for using ID11 pipeline! Session ended.")
#    st.stop()



# Create the five tabs
tab1, tabiq, tabfitiq, tab2, tab3 = st.tabs(["⚙️ Configure Experiment", "📈 Plot raw data","📊 I(q) Frame evolution ","🧮 Extract xPDF", "📊 G(r) Frame evolution "])


with tab1:
    cfg = configure_fw.render()

with tabiq:
    plot_iq_fw.render(cfg)

with tabfitiq:
    fit_iq_fw.render()

with tab2:
    extract_pdf_fw.render(cfg)

with tab3:
    gr_evolution_fw.render()
