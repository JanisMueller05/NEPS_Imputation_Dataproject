import pandas as pd
import pyreadstat
import streamlit as st
from pathlib import Path

@st.cache_data
def _scan_dta_files(directory_path: Path) -> list[Path]:
    return sorted(directory_path.rglob("*.dta"))

class CompPage:
    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)

    def get_dta_files(self) -> list[Path]:
        return _scan_dta_files(self.base_dir)

    @staticmethod
    @st.cache_data
    def load_stata(file_path: str) -> pd.DataFrame:
        # Versuch 1: pyreadstat
        try:
            df, _ = pyreadstat.read_dta(file_path, row_limit=4000, apply_value_formats=False)
            return df
        except Exception:
            pass

        # Versuch 2: pandas Fallback
        try:
            with pd.read_stata(file_path, iterator=True, convert_categoricals=False, convert_dates=False) as reader:
                return reader.read(4000)
        except Exception:
            return pd.DataFrame()

    def show_header(self, files: list[Path]) -> Path:
        col_title, col_select = st.columns([3, 1])
        with col_title:
            st.title("COMP Daten-Übersicht (.dta)")
        with col_select:
            return st.selectbox("Wähle ein Datenblatt:", files, format_func=lambda x: x.name)

    def show_metrics(self, df: pd.DataFrame) -> None:
        c1, c2 = st.columns(2)
        c1.metric("Spalten (Variablen)", len(df.columns))
        c2.metric("Geladene Zeilen", len(df))

    def display_data(self, file_path: Path) -> None:
        df = self.load_stata(str(file_path))
        if df.empty:
            st.error("Fehler beim Laden oder Datei ist leer.")
            return

        self.show_metrics(df)
        st.dataframe(df, use_container_width=True)

    def render(self) -> None:
        files = self.get_dta_files()

        if not files:
            st.warning("Keine .dta-Dateien gefunden.")
            return

        selected = self.show_header(files)
        if selected:
            self.display_data(selected)
