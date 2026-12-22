import streamlit as st
from analyse import AnalysePage
from Comp import CompPage
from SUF_SC6 import SufPage
from imputation import Imputations

SUF_DIR = "/home/janis/UNI/B-SDC/Datenprojekt NEPS/SC6_D_17-0-0"
COMP_DIR = "/home/janis/UNI/B-SDC/Datenprojekt NEPS/NEPScomp_D_Stata_1-0-0"


class DashboardApp:
    def init_session(self) -> None:
        if "page" not in st.session_state:
            st.session_state.page = "home"

    def set_page(self, page_name: str) -> None:
        st.session_state.page = page_name
        st.rerun()

    def render_menu_button(self, label: str, target_page: str) -> None:
        if st.button(label):
            self.set_page(target_page)

    def render_home(self) -> None:
        st.title("Hauptmenü")
        self.render_menu_button("SUF-Daten", "suf")
        self.render_menu_button("COMP-Daten", "comp")
        self.render_menu_button("Analysen", "analysen")
        self.render_menu_button("Imputations", "imputations")

    def render_back_button(self) -> None:
        if st.button("Zurück zum Start"):
            self.set_page("home")

    def render_page_content(self) -> None:
        current_page = st.session_state.page

        if current_page == "suf":
            SufPage(SUF_DIR).render()
        elif current_page == "comp":
            CompPage(COMP_DIR).render()
        elif current_page == "analysen":
            AnalysePage(SUF_DIR, COMP_DIR).render()
        elif current_page == "imputations":
            Imputations(SUF_DIR, COMP_DIR).render()

    def run(self) -> None:
        self.init_session()

        if st.session_state.page == "home":
            self.render_home()
        else:
            self.render_back_button()
            self.render_page_content()


if __name__ == "__main__":
    DashboardApp().run()