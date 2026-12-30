from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyreadstat
import seaborn as sns
import statsmodels.formula.api as smf
import streamlit as st
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

WAVE_YEARS: dict[int, int] = {
    1: 2007, 2: 2009, 3: 2010, 4: 2011, 5: 2012, 6: 2013,
    7: 2014, 8: 2015, 9: 2016, 10: 2017, 11: 2018, 12: 2019,
    13: 2020, 14: 2021, 15: 2022, 16: 2023, 17: 2024,
}
DEFAULT_MISSING_CODES: list[int] = [-97, -98]
EDGE_COMPARISON_COLS: tuple[str, ...] = ("t514001", "t514003", "t514009", "t525206", "t514002")

EDUCATION_CLUSTER_INFO: dict[int, str] = {
    1: "0-2 (kein Abschluss, Hauptschule mit/ohne Ausbildung)",
    2: "3-4 (Mittlere Reife mit/ohne Ausbildung)",
    3: "5-8 (Hochschulreife, FH, Universitaet)",
}

VAR_LEXICON: dict[str, dict[str, str]] = {
    "t510010": {
        "label": "Einkommen",
        "frage": "Monatliches Nettoeinkommen (Target)",
        "antworten": "Numerisch; -97 Verweigerung, -98 Weiss nicht",
    },
    "t510011_g1": {
        "label": "Einkommen (Kategorien)",
        "frage": "Kategoriale Nachfrage zum Einkommen",
        "antworten": "Einkommensklassen (Fallback bei -97/-98)",
    },
    "t520000": {
        "label": "Koerpergewicht",
        "frage": "Koerpergewicht in kg (Target)",
        "antworten": "Numerisch; -97 Verweigerung, -98 Weiss nicht",
    },
    "Alter": {
        "label": "Alter",
        "frage": "Abgeleitet aus Erhebungsjahr minus Geburtsjahr",
        "antworten": "Numerisch (Jahre)",
    },
    "t514001": {
        "label": "Lebenszufriedenheit",
        "frage": "Wie zufrieden sind Sie gegenwaertig, alles in allem, mit Ihrem Leben?",
        "antworten": "Skala (typisch 0-10)",
    },
    "t514002": {
        "label": "Zufriedenheit Besitz",
        "frage": "Wie zufrieden sind Sie mit dem, was Sie haben (Geld und Dinge)?",
        "antworten": "Skala (typisch 0-10)",
    },
    "t514003": {
        "label": "Gesundheitszufriedenheit",
        "frage": "Wie zufrieden sind Sie mit Ihrer Gesundheit?",
        "antworten": "Skala (typisch 0-10)",
    },
    "t514009": {
        "label": "Arbeitszufriedenheit",
        "frage": "Wie zufrieden sind Sie mit Ihrer Arbeit?",
        "antworten": "Skala (typisch 0-10)",
    },
    "t525206": {
        "label": "Alkohol",
        "frage": "Wie oft nehmen Sie ein alkoholisches Getraenk zu sich?",
        "antworten": "1 Nie, 2 <=1x/Monat, 3 2-4x/Monat, 4 2-3x/Woche, 5 >=4x/Woche",
    },
    "t521050": {
        "label": "Koerperliche Gesundheit (Tage)",
        "frage": "An wie vielen Tagen in den letzten 30 Tagen ging es Ihnen wegen koerperlicher Gesundheit nicht gut?",
        "antworten": "Numerisch (0-30 Tage)",
    },
    "t521051": {
        "label": "Seelisches Befinden (Tage)",
        "frage": "An wie vielen Tagen in den letzten 30 Tagen ging es Ihnen wegen seelischem Befinden nicht gut?",
        "antworten": "Numerisch (0-30 Tage)",
    },
    "tx28101": {
        "label": "Bildungsabschluss",
        "frage": "Hoechster allgemeinbildender/beruflicher Bildungsabschluss",
        "antworten": "0 kein, 1-2 Hauptschule, 3-4 Mittlere Reife, 5-6 Hochschulreife, 7 FH, 8 Uni",
    },
    "Schulabschluss_cluster": {
        "label": "Bildung (Cluster)",
        "frage": "Geclusterter Bildungsabschluss aus tx28101",
        "antworten": "1: 0-2 | 2: 3-4 | 3: 5-8",
    },
    "t700001": {
        "label": "Geschlecht",
        "frage": "Geschlecht der Befragten",
        "antworten": "1 maennlich, 2 weiblich",
    },
    "ts23223_g1": {
        "label": "Arbeit: Stunden/Woche",
        "frage": "Wie viele Stunden pro Woche arbeiten Sie dort derzeit?",
        "antworten": "Numerisch",
    },
    "ts23901": {
        "label": "Erwerbstaetigkeit",
        "frage": "Aktuelle Erwerbstaetigkeit",
        "antworten": "1 aktuell ja, 2 aktuell nein aber im letzten Jahr, 3 nicht im letzten Jahr",
    },
    "tx29003": {
        "label": "Muttersprache deutsch",
        "frage": "Deutsch als Muttersprache",
        "antworten": "1 ja, 2 nein",
    },
    "th10025": {
        "label": "Haushalt: Auskommen",
        "frage": "Wie kommt Ihr Haushalt mit dem monatlichen Einkommen ueber die Runden?",
        "antworten": "1 grosse Schwierigkeiten, 2 einige Schwierigkeiten, 3 einigermassen leicht, 4 leicht",
    },
    "t520001": {
        "label": "Koerpergroesse",
        "frage": "Koerpergroesse (in Imputation hilfreich, hier nicht im Missing-Check)",
        "antworten": "Numerisch",
    },
    "t527101": {
        "label": "Sport/Woche",
        "frage": "Wie viele Stunden Sport pro Woche?",
        "antworten": "1 <=1h, 2 >1-2h, 3 >2-4h, 4 >4h",
    },
}

TARGET_CONFIG: dict[str, dict] = {
    "t510010": {
        "title": "Einkommen",
        "wave": 7,
        "num": ["t514001", "Alter", "t514002", "t514009", "ts23223_g1", "t521051"],
        "cat": ["tx28101", "t700001", "ts23901", "tx29003", "th10025"],
    },
    "t520000": {
        "title": "Koerpergewicht",
        "wave": 7,
        "num": ["Alter", "t527101", "t514001", "t514003", "t521050", "t521051", "t525206"],
        "cat": ["tx28101", "t700001"],
    },
}


@st.cache_data
def load_stata_cols(file_path: Path, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Laedt ausgewaehlte Spalten einer Stata-Datei oder gibt ein leeres DataFrame zurueck."""
    if not file_path.exists():
        st.warning(f"Datei nicht gefunden: {file_path}")
        return pd.DataFrame()

    df, _ = pyreadstat.read_dta(
        str(file_path),
        usecols=list(columns) if columns else None,
        apply_value_formats=False,
        encoding="latin1",
    )
    return df


class AnalysePage:
    """Deskriptive Missing-Analyse fuer Einkommen und Koerpergewicht in NEPS."""

    def __init__(self, suf_dir: str, comp_dir: str, wave: int = 7):
        """Initialisiert Pfade und Standardwelle."""
        self.suf_dir = Path(suf_dir)
        self.comp_dir = Path(comp_dir)
        self.wave = wave

    def load_all_datasets(self) -> dict[str, pd.DataFrame]:
        """Laedt alle benoetigten NEPS-Datensaetze ohne WLE und ohne t733004."""
        file_cols: dict[str, tuple[Path, tuple[str, ...]]] = {
            "suf_profile": (
                self.suf_dir / r"Stata14\SC6_CohortProfile_D_17-0-0.dta",
                ("ID_t", "wave", "tx8601y"),
            ),
            "suf_target": (
                self.suf_dir / r"Stata14\SC6_pTarget_D_17-0-0.dta",
                (
                    "ID_t", "wave", "t510010", "t510011_g1", "t520000", "t520001",
                    "t700001", "t514001", "t514002", "t514003", "t514009", "t525206",
                    "t527101", "t527040", "t527017", "t514600", "t514602", "t700020",
                    "t700101_g1", "t741001", "th10025", "t405000_g2", "t521050", "t521051",
                ),
            ),
            "suf_basics": (
                self.suf_dir / r"Stata14\SC6_Basics_D_17-0-0.dta",
                ("ID_t", "t70000y", "tx28101", "tx28102", "tx29003", "tx29004", "tx29005"),
            ),
            "suf_biography": (
                self.suf_dir / r"Stata14\SC6_Biography_D_17-0-0.dta",
                ("ID_t", "wave", "splink"),
            ),
            "suf_spEmp": (
                self.suf_dir / r"Stata14\SC6_spEmp_D_17-0-0.dta",
                ("ID_t", "splink", "ts23901", "ts23223_g1"),
            ),
        }

        datasets: dict[str, pd.DataFrame] = {}
        for key, (path, cols) in file_cols.items():
            df = load_stata_cols(path, cols)
            if not df.empty:
                datasets[key] = df
        return datasets

    def _label(self, col: str) -> str:
        """Gibt das deutsche Label einer Variable zurueck."""
        return VAR_LEXICON.get(col, {}).get("label", col)

    def _has_usable_col(self, df: pd.DataFrame, col: str, min_unique: int = 2) -> bool:
        """Prueft, ob eine Spalte existiert und genug Auspraegungen hat."""
        return col in df.columns and df[col].dropna().nunique() >= min_unique

    def _missing_mask(self, df: pd.DataFrame, target_var: str) -> pd.Series:
        """Erzeugt eine Maske fuer echte Missing-Codes (-97 und -98)."""
        return df[target_var].isin(DEFAULT_MISSING_CODES)

    def _merge_profile_and_age(self, df: pd.DataFrame, data: dict[str, pd.DataFrame], wave: int) -> pd.DataFrame:
        """Mergt CohortProfile und Basics und berechnet das Alter."""
        if "suf_profile" not in data or "suf_basics" not in data:
            return df
        profile = data["suf_profile"].loc[data["suf_profile"]["wave"] == wave, ["ID_t", "tx8601y"]].drop_duplicates("ID_t")
        basics = data["suf_basics"].drop_duplicates("ID_t")
        merged = df.merge(profile, on="ID_t", how="left").merge(basics, on="ID_t", how="left")
        survey_year = merged["tx8601y"].where(merged["tx8601y"] > 0, np.nan).fillna(merged["wave"].map(WAVE_YEARS))
        birth_year = merged["t70000y"].where(merged["t70000y"] > 0, np.nan)
        merged["Alter"] = survey_year - birth_year
        return merged

    def _merge_emp_spell(self, df: pd.DataFrame, data: dict[str, pd.DataFrame], wave: int) -> pd.DataFrame:
        """Mergt Erwerbsstatus und Wochenstunden aus Biography und spEmp."""
        if "suf_biography" not in data or "suf_spEmp" not in data:
            return df
        bio = data["suf_biography"].loc[data["suf_biography"]["wave"] == wave, ["ID_t", "splink"]]
        emp = data["suf_spEmp"].drop_duplicates(["ID_t", "splink"])
        bio_emp = bio.merge(emp, on=["ID_t", "splink"], how="left").drop_duplicates("ID_t")
        return df.merge(bio_emp[["ID_t", "ts23901", "ts23223_g1"]], on="ID_t", how="left")

    def build_wave_dataframe(self, data: dict[str, pd.DataFrame], wave: int) -> pd.DataFrame:
        """Baut das Wellen-DataFrame aus Ziel-, Basis- und Biografiedaten."""
        target = data["suf_target"]
        df = target.loc[target["wave"] == wave].drop_duplicates("ID_t").copy()
        df = self._merge_profile_and_age(df, data, wave)
        return self._merge_emp_spell(df, data, wave)

    def _render_lexicon_and_wave_missings(self, data: dict[str, pd.DataFrame]) -> None:
        """Zeigt zu Beginn das Variablen-Lexikon sowie echte Missings einmal pro Welle."""
        used_cols = ["Alter", "Schulabschluss_cluster"]
        for cfg in TARGET_CONFIG.values():
            used_cols.extend(cfg["num"])
            used_cols.extend(cfg["cat"])
        unique_cols = list(dict.fromkeys(used_cols))

        lex_rows = []
        for col in unique_cols:
            info = VAR_LEXICON.get(col, {})
            lex_rows.append({
                "Variable": col,
                "Label": info.get("label", col),
                "Frage": info.get("frage", ""),
                "Antwortmoeglichkeiten": info.get("antworten", ""),
            })
        with st.expander("Variablen-Lexikon (verwendete Kovariablen)", expanded=True):
            st.dataframe(pd.DataFrame(lex_rows), hide_index=True)
            st.caption(
                "Bildungs-Clustering (tx28101): "
                + " | ".join(f"Cluster {k}: {v}" for k, v in EDUCATION_CLUSTER_INFO.items())
            )

        waves = sorted({cfg["wave"] for cfg in TARGET_CONFIG.values()})
        for wave in waves:
            df_wave = self.build_wave_dataframe(data, wave=wave)
            wave_targets = [var for var, cfg in TARGET_CONFIG.items() if cfg["wave"] == wave and var in df_wave.columns]
            rows = []
            for var in wave_targets:
                total = len(df_wave)
                m97 = int((df_wave[var] == -97).sum())
                m98 = int((df_wave[var] == -98).sum())
                rows.append({
                    "Zielvariable": f"{self._label(var)} ({var})",
                    "n_Welle": total,
                    "echte_Missings (-97/-98)": m97 + m98,
                    "-97": m97,
                    "-98": m98,
                    "Anteil_%": round((m97 + m98) / total * 100, 1) if total else 0.0,
                })
            st.markdown(f"**Missings der Zielvariablen in Welle {wave}:**")
            st.dataframe(pd.DataFrame(rows), hide_index=True)

    def _clean_non_negative(self, df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
        """Setzt negative NEPS-Codes in Kovariaten auf NaN."""
        out = df.copy()
        for col in cols:
            if col in out.columns:
                num = pd.to_numeric(out[col], errors="coerce")
                out[col] = num.where(num >= 0, np.nan)
        return out

    def _cluster_schulabschluss(self, s: pd.Series) -> pd.Series:
        """Clustert tx28101 in 3 Stufen (1: 0-2, 2: 3-4, 3: 5-8)."""
        num = pd.to_numeric(s, errors="coerce")
        cut = pd.cut(num, bins=[-np.inf, 2, 4, np.inf], labels=[1, 2, 3], right=True)
        return pd.Series(np.asarray(cut, dtype=float), index=s.index)

    def _covariate_missing_table(self, df_wave: pd.DataFrame, target_var: str, cols: list[str]) -> pd.DataFrame:
        """Zeigt Missing-Zahlen fuer Zielvariable und Kovariaten auf dem Wellen-DataFrame."""
        total = len(df_wave)
        rows = []
        for col in [target_var] + cols:
            if col not in df_wave.columns:
                continue
            num = pd.to_numeric(df_wave[col], errors="coerce")
            valid = int((num >= 0).sum())
            code_miss = int(num.isin(DEFAULT_MISSING_CODES).sum())
            other_miss = total - valid - code_miss
            rows.append({
                "Variable": self._label(col),
                "Rolle": "Target" if col == target_var else "Kovariate",
                "gueltig": valid,
                "-97/-98": code_miss,
                "sonst_fehlend": other_miss,
                "missing_%": round((code_miss + other_miss) / total * 100, 1) if total else 0.0,
            })
        return pd.DataFrame(rows)

    def _income_fallback_block(self, df: pd.DataFrame) -> None:
        """Zeigt den Fallback auf t510011_g1 inkl. Einordnung zum Unbehagen."""
        if "t510011_g1" not in df.columns:
            return
        rows = []
        for label, code in [("Verweigert (-97)", -97), ("Weiss nicht (-98)", -98)]:
            sub = df.loc[df["t510010"] == code, "t510011_g1"]
            ans = int((sub >= 0).sum())
            rows.append({
                "Status": label,
                "n": len(sub),
                "Antwort_t510011_g1": ans,
                "Anteil_%": round(ans / len(sub) * 100, 1) if len(sub) else 0.0,
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.caption(
            "Hinweis: Viele -97/-98-Faelle beantworten noch die kategoriale Frage (t510011_g1) – "
            "das zeigt Unbehagen bei der exakten Antwort."
        )

    def _calc_smd(self, obs: pd.Series, miss: pd.Series) -> float:
        """Berechnet die standardisierte Mittelwertdifferenz."""
        pooled = np.sqrt((obs.var(ddof=1) + miss.var(ddof=1)) / 2)
        return 0.0 if pooled == 0 or np.isnan(pooled) else float((miss.mean() - obs.mean()) / pooled)

    def _bivariate_numeric(self, df: pd.DataFrame, cols: list[str], indicator: str) -> pd.DataFrame:
        """Berechnet Mittelwerte, SMD, Welch-t und p-Wert fuer metrische Kovariaten."""
        rows = []
        for col in cols:
            if not self._has_usable_col(df, col):
                continue
            sub = df[[col, indicator]].dropna()
            obs = sub.loc[sub[indicator] == 0, col]
            miss = sub.loc[sub[indicator] == 1, col]
            if len(obs) < 2 or len(miss) < 2:
                continue
            t_stat, p_val = stats.ttest_ind(obs, miss, equal_var=False)
            rows.append({
                "Variable": self._label(col),
                "Mean_OK": round(float(obs.mean()), 2),
                "Mean_Miss": round(float(miss.mean()), 2),
                "SMD": round(self._calc_smd(obs, miss), 3),
                "p_Welch": round(float(p_val), 4),
            })
        return pd.DataFrame(rows)

    def _bivariate_categorical(self, df: pd.DataFrame, cols: list[str], indicator: str) -> pd.DataFrame:
        """Berechnet Cramers V, p-Wert und Missing-Spannweite."""
        rows = []
        for col in cols:
            if not self._has_usable_col(df, col):
                continue
            sub = df[[col, indicator]].dropna()
            tab = pd.crosstab(sub[col].astype(str), sub[indicator])
            if tab.empty or min(tab.shape) < 2:
                continue
            chi2, p_val, _, _ = stats.chi2_contingency(tab)
            denom = tab.to_numpy().sum() * (min(tab.shape) - 1)
            v = float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0
            rates = sub.groupby(sub[col].astype(str), observed=True)[indicator].mean().mul(100)
            rows.append({
                "Variable": self._label(col),
                "Cramers_V": round(v, 3),
                "p_Chi2": round(float(p_val), 4),
                "Min_%": round(float(rates.min()), 1),
                "Max_%": round(float(rates.max()), 1),
            })
        return pd.DataFrame(rows).sort_values("Cramers_V", ascending=False) if rows else pd.DataFrame()

    def _plot_bar(self, df: pd.DataFrame, col: str, indicator: str, title: str, ax) -> None:
        """Zeichnet ein kompaktes Balkendiagramm der Missing-Rate inkl. n je Kategorie."""
        plot_df = df[[col, indicator]].dropna().copy()
        plot_df["Grp"] = plot_df[col].astype(str)
        summary = (
            plot_df.groupby("Grp", observed=True)[indicator]
            .agg(rate=lambda s: float(s.mean()) * 100, count="count")
            .reset_index()
        )
        bars = ax.bar(summary["Grp"], summary["rate"], color="#4C72B0")
        for bar, (_, row) in zip(bars, summary.iterrows()):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.4,
                f"{h:.1f}%\n(n={int(row['count'])})",
                ha="center",
                va="bottom",
                fontsize=6.5,
            )
        max_h = float(summary["rate"].max()) if not summary.empty else 0.0
        ax.set_ylim(0, max(max_h * 1.3 + 1, 5))
        ax.set_title(f"{title}: Missing-Quote nach {self._label(col)}", fontsize=8)
        ax.set_ylabel("Missing (%)", fontsize=7.5)
        ax.tick_params(axis="x", rotation=0, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)

    def _plot_boxplot(self, df: pd.DataFrame, col: str, indicator: str, title: str, ax) -> None:
        """Zeichnet einen Boxplot mit Fehlend links, Vorhanden rechts und Punkt als Mittelwert."""
        plot_df = df[[col, indicator]].dropna().copy()
        plot_df["Status"] = plot_df[indicator].map({1: "Fehlend", 0: "Vorhanden"})
        sns.boxplot(
            data=plot_df,
            x="Status",
            y=col,
            order=["Fehlend", "Vorhanden"],
            ax=ax,
            showmeans=True,
            meanprops={
                "marker": "o",
                "markerfacecolor": "white",
                "markeredgecolor": "black",
                "markersize": 4.5,
            },
            width=0.5,
        )
        ax.set_title(f"{title}: {self._label(col)} (Fehlend vs. Vorhanden)", fontsize=8)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=0, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)

    def _plot_satisfaction_edges(self, df: pd.DataFrame, col: str, indicator: str, title: str, ax) -> None:
        """Zeichnet Balken fuer die Verteilung einer Skala (Raender & Gruppen-n in der Legende)."""
        plot_df = df[[col, indicator]].dropna().copy()
        plot_df["Skala"] = pd.to_numeric(plot_df[col], errors="coerce").round().astype("Int64")
        plot_df = plot_df.dropna(subset=["Skala"])
        plot_df["Status"] = plot_df[indicator].map({1: "Fehlend", 0: "Vorhanden"})

        ct = pd.crosstab(plot_df["Skala"], plot_df["Status"], normalize="columns").mul(100)
        cols_order = [c for c in ["Fehlend", "Vorhanden"] if c in ct.columns]
        counts = plot_df["Status"].value_counts()
        rename_map = {k: f"{k} (n={int(counts.get(k, 0))})" for k in cols_order}

        ct[cols_order].rename(columns=rename_map).plot(
            kind="bar", ax=ax, color=["#DD8452", "#4C72B0"], width=0.8
        )
        ax.set_title(f"{title}: {self._label(col)} – Verteilung & Raender", fontsize=8)
        ax.set_xlabel("")
        ax.set_ylabel("Anteil (%)", fontsize=7.5)
        ax.tick_params(axis="x", rotation=0, labelsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.legend(fontsize=6.5)

    def _render_compact_charts(self, df: pd.DataFrame, num_cols: list[str], cat_cols: list[str], indicator: str, title: str) -> None:
        """Rendert kleine Grafiken im 2-Spalten-Raster."""
        tasks: list[tuple[str, str]] = []
        for c in cat_cols:
            if self._has_usable_col(df, c):
                tasks.append(("bar", c))
        for c in num_cols:
            if self._has_usable_col(df, c):
                tasks.append(("box", c))
                if c in EDGE_COMPARISON_COLS:
                    tasks.append(("sat", c))

        cols = st.columns(2)
        for i, (kind, col) in enumerate(tasks):
            fig, ax = plt.subplots(figsize=(5.0, 2.7))
            if kind == "bar":
                self._plot_bar(df, col, indicator, title, ax)
            elif kind == "sat":
                self._plot_satisfaction_edges(df, col, indicator, title, ax)
            else:
                self._plot_boxplot(df, col, indicator, title, ax)
            plt.tight_layout()
            cols[i % 2].pyplot(fig)
            plt.close(fig)

    def _logit_and_or(self, df: pd.DataFrame, indicator: str, num_cols: list[str], cat_cols: list[str]) -> None:
        """Berechnet Logit-AUC und Odds Ratios auf vollstaendigen Faellen ohne Imputation."""
        valid_num = [c for c in num_cols if self._has_usable_col(df, c)]
        valid_cat = [c for c in cat_cols if self._has_usable_col(df, c)]
        data = df[[indicator] + valid_num + valid_cat].dropna().copy()
        if len(data) < 50 or data[indicator].nunique() < 2:
            st.caption("Multivariater Logit-Check uebersprungen.")
            return

        x = data[valid_num + valid_cat]
        y = data[indicator]
        x_tr, x_te, y_tr, y_te = train_test_split(x, y, test_size=0.3, stratify=y, random_state=42)
        prep = ColumnTransformer([
            ("num", StandardScaler(), valid_num),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), valid_cat),
        ])
        model = make_pipeline(prep, LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42))
        model.fit(x_tr, y_tr)
        auc = round(float(roc_auc_score(y_te, model.predict_proba(x_te)[:, 1])), 3)
        st.dataframe(pd.DataFrame([{"Logit_AUC": auc, "n_complete": len(data)}]), hide_index=True)

        terms = list(valid_num) + [f"C({c})" for c in valid_cat]
        try:
            sm_model = smf.logit(formula=f"{indicator} ~ " + " + ".join(terms), data=data).fit(disp=False, maxiter=200)
            ci = sm_model.conf_int()
            or_df = pd.DataFrame({
                "Odds Ratio": np.exp(sm_model.params),
                "CI_low": np.exp(ci[0]),
                "CI_high": np.exp(ci[1]),
                "p": sm_model.pvalues,
            }).drop(index="Intercept", errors="ignore")
            or_df.index = [
                self._label(idx.split("[")[0].replace("C(", "").rstrip(")")) if idx.startswith("C(") else self._label(idx)
                for idx in or_df.index
            ]
            st.dataframe(or_df.round(4))
        except Exception:
            st.caption("Odds Ratios nicht stabil schaetzbar.")

    def run_target_analysis(self, data: dict[str, pd.DataFrame], target_var: str) -> None:
        """Fuehrt die deskriptive Missing-Analyse fuer eine Zielvariable aus."""
        cfg = TARGET_CONFIG[target_var]
        wave = cfg["wave"]
        title = cfg["title"]
        df_wave = self.build_wave_dataframe(data, wave=wave)
        if target_var not in df_wave.columns:
            return

        with st.expander(f"{title} ({target_var}) - Welle {wave}", expanded=True):
            if target_var == "t510010":
                self._income_fallback_block(df_wave)

            raw_covs = [c for c in (cfg["num"] + cfg["cat"]) if c != "Alter" and c in df_wave.columns]
            st.dataframe(self._covariate_missing_table(df_wave, target_var, raw_covs), hide_index=True)

            base = df_wave.loc[(df_wave[target_var] >= 0) | df_wave[target_var].isin(DEFAULT_MISSING_CODES)].copy()
            num_cols = [c for c in cfg["num"] if c in base.columns]
            cat_cols = [c for c in cfg["cat"] if c in base.columns]

            base = self._clean_non_negative(base, num_cols + cat_cols)
            if "tx28101" in base.columns:
                base["Schulabschluss_cluster"] = self._cluster_schulabschluss(base["tx28101"])
                cat_cols = [c if c != "tx28101" else "Schulabschluss_cluster" for c in cat_cols]

            indicator = f"missing_{target_var}"
            base[indicator] = self._missing_mask(base, target_var).astype(int)

            st.dataframe(self._bivariate_numeric(base, num_cols, indicator), hide_index=True)
            cat_tbl = self._bivariate_categorical(base, cat_cols, indicator)
            if not cat_tbl.empty:
                st.dataframe(cat_tbl, hide_index=True)

            self._render_compact_charts(base, num_cols, cat_cols, indicator, title)
            mv_num = [c for c in num_cols if c != target_var]
            self._logit_and_or(base, indicator, mv_num, cat_cols)

    def run_my_analyses(self, data: dict[str, pd.DataFrame]) -> None:
        """Startet die Auswertung fuer Einkommen und Koerpergewicht."""
        if "suf_target" not in data:
            st.warning("suf_target fehlt.")
            return
        self._render_lexicon_and_wave_missings(data)
        for target_var in ("t510010", "t520000"):
            self.run_target_analysis(data, target_var)

    def render(self) -> None:
        """Rendert die Streamlit-Seite."""
        st.title("Datenanalysen")
        data = self.load_all_datasets()
        if data:
            self.run_my_analyses(data)