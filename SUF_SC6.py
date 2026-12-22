from pathlib import Path
import pandas as pd
import pyreadstat
import streamlit as st


@st.cache_data
def load_suf_file(file_path: Path, row_limit: int | None = 100) -> pd.DataFrame:
    if not file_path.exists():
        st.error(f"Datei nicht gefunden: {file_path}")
        return pd.DataFrame()
    try:
        df, _ = pyreadstat.read_dta(
            str(file_path),
            apply_value_formats=False,
            encoding="latin1",
            row_limit=row_limit
        )
        return df
    except Exception as e:
        st.error(f"Fehler beim Laden von {file_path.name}: {e}")
        return pd.DataFrame()

@st.cache_data
def _scan_dta_files(directory_path: Path) -> list[Path]:
    return sorted(directory_path.rglob("*.dta"))

class SufPage:
    def __init__(self, suf_dir: str):
        self.suf_dir = Path(suf_dir)

    def fetch_available_files(self) -> list[Path]:
        return _scan_dta_files(self.suf_dir)

    def build_file_options(self, files: list[Path]) -> dict[str, Path]:
        return {file.relative_to(self.suf_dir).as_posix(): file for file in files}

    def render_file_selector(self, file_options: dict[str, Path]) -> Path | None:
        selected_display_name = st.selectbox("Datei auswählen:", list(file_options.keys()))
        return file_options.get(selected_display_name) if selected_display_name else None

    def render_data_view(self, file_path: Path) -> None:
        df = load_suf_file(file_path)
        if not df.empty:
            st.success(f"{file_path.name} erfolgreich geladen (Zeige die ersten {len(df)} Zeilen)")
            st.dataframe(df, use_container_width=True)

    def render_title(self) -> None:
        st.title("SUF SC6 Daten")

    def render(self) -> None:
        self.render_title()

        files = self.fetch_available_files()
        if not files:
            st.warning("Keine .dta Dateien im Verzeichnis gefunden.")
            return

        file_options = self.build_file_options(files)
        selected_file = self.render_file_selector(file_options)

        if selected_file:
            self.render_data_view(selected_file)
