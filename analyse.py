from logging import root
from math import exp
from pathlib import Path

import pandas as pd
import numpy as np
import pyreadstat
import streamlit as st
from matplotlib import axis
from scipy import stats
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import statsmodels.formula.api as smf



@st.cache_data
def load_stata_cols(file_path: Path, columns: tuple[str, ...] | None = None) -> pd.DataFrame:
    if not file_path.exists():
        st.error(f"Datei nicht gefunden: {file_path}")
        return pd.DataFrame()

    df, _ = pyreadstat.read_dta(
        str(file_path),
        usecols=list(columns) if columns else None,
        apply_value_formats=False,
        encoding="latin1",
    )
    return df


class AnalysePage:
    def __init__(self, suf_dir: str, comp_dir: str):
        self.suf_dir = Path(suf_dir)
        self.comp_dir = Path(comp_dir)

    def resolve_path(self, base_dir: Path, relative_path: str) -> Path:
        return base_dir / Path(relative_path)


    def load_dataset(self, file_path: Path) -> pd.DataFrame:
        return load_stata_cols(file_path, ())

    def load_all_datasets(self) -> dict[str, pd.DataFrame]:
        file_cols: dict[str, tuple[Path, tuple[str, ...]]] = {
            "suf_profile": (
                self.suf_dir / r"Stata14\SC6_CohortProfile_D_17-0-0.dta",
                ("ID_t", "wave", "tx8601y"),
            ),
            "suf_target": (
                self.suf_dir / r"Stata14\SC6_pTarget_D_17-0-0.dta",
                ("ID_t", "wave", "t510010", "t520000", "t700001", "t514001", "t514003"),
            ),
            "suf_basics": (
                self.suf_dir / r"Stata14\SC6_Basics_D_17-0-0.dta",
                ("ID_t", "t70000y", "tx28101", "tx29003"),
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

    def run_my_analyses(self, data: dict[str, pd.DataFrame]) -> None:
        st.subheader("Ergebnisse")

        df_target = data["suf_target"]
        df_basics = data["suf_basics"]
        df_profile = data["suf_profile"]
        #df_competencies = data["suf_competencies"]
        df_spEmp = data["suf_spEmp"]
        df_biography = data["suf_biography"]
        #df_unemp = data["suf_unemp"]

        # def create_dataframe(target_var, wave):
        #     # 1. Basis: CohortProfile & Alter berechnen
        #     df = df_profile[df_profile["wave"] == wave][["ID_t", "wave", "tx8601y"]].copy()
        #     df = df.merge(df_basics[["ID_t", "t70000y"]], on="ID_t", how="left")
        #
        #     valid_survey_year = df["tx8601y"].where(df["tx8601y"] > 0, np.nan)
        #     valid_birth_year = df["t70000y"].where(df["t70000y"] > 0, np.nan)
        #     df["Alter"] = valid_survey_year - valid_birth_year
        #
        #     # 2. Biography für die Welle filtern & spEmp über (ID_t, splink) daran mergen
        #     bio_wave = df_biography[df_biography["wave"] == wave][["ID_t", "splink"]]
        #     spemp_cols = df_spEmp[["ID_t", "splink", "ts23901"]]  # gewünschte spEmp-Spalten
        #     bio_merged = bio_wave.merge(spemp_cols, on=["ID_t", "splink"], how="left")
        #
        #     # Falls eine Person mehrere Episoden in der Welle hat: 1 Zeile pro ID_t behalten
        #     bio_merged = bio_merged.drop_duplicates(subset=["ID_t"])
        #
        #     # 3. Biography + spEmp an den Haupt-DataFrame mergen
        #     df = df.merge(bio_merged, on="ID_t", how="left")
        #
        #     # 4. Zielvariable & restliche Kovariaten mergen
        #     df_target_wave = df_target[df_target["wave"] == wave][
        #         ["ID_t", target_var, "t700001", "t514001", "t514003"]
        #     ]
        #     df = df.merge(df_target_wave, on="ID_t", how="left")
        #
        #     df = df.merge(
        #         df_basics[["ID_t", "tx28101", "tx29004"]],
        #         on="ID_t",
        #         how="left",
        #     )
        #
        #     # 5. Umbenennen
        #     df = df.rename(
        #         columns={
        #             "t700001": "Geschlecht",
        #             "t514001": "Zufriedenheit_Leben",
        #             "t514003": "Zufriedenheit_Gesundheit",
        #             "tx28101": "Schulabschluss",
        #             "ts23901": "erwerbstaetig",
        #             "tx29004": "Staatsangehoerigkeit_deutsch",
        #         }
        #     )
        #     st.write(df)
        #     st.write(len(df))
        #     st.write(df["Alter"].isnull().sum())
        #     st.write(
        #         "Werteverteilung von t510010 vor Filter:",
        #         df[df[target_var] < 0][target_var].value_counts(),
        #     )
        #
        #     return df

        WAVE_YEARS = {
            1: 2007, 2: 2009, 3: 2010, 4: 2011, 5: 2012, 6: 2013,
            7: 2014, 8: 2015, 9: 2016, 10: 2017, 11: 2018, 12: 2019,
            13: 2020, 14: 2021, 15: 2022, 16: 2023, 17: 2024,
        }

        def create_dataframe(target_var: str, target_name: str, wave: int) -> pd.DataFrame:
            # 1. Basis: pTarget für die gewünschte Welle
            target_cols = ["ID_t", "wave", target_var, "t700001", "t514001", "t514003"]
            df = df_target.loc[df_target["wave"] == wave, target_cols].drop_duplicates(subset=["ID_t"]).copy()
            st.write(
                f"Start pTarget (Welle {wave}): n = {len(df)} | {target_var} vorhanden: {df[target_var].notna().sum()}")

            # 2. CohortProfile für die Welle an df mergen
            profile_w = df_profile.loc[df_profile["wave"] == wave, ["ID_t", "tx8601y"]].drop_duplicates(subset=["ID_t"])
            df = df.merge(profile_w, on="ID_t", how="left")
            st.write(f"Nach CohortProfile: n = {len(df)} | tx8601y vorhanden: {df['tx8601y'].notna().sum()}")

            # 3. Spell-Daten (spEmp) an Biography (für die Welle) und dann an df mergen
            bio_wave = df_biography.loc[df_biography["wave"] == wave, ["ID_t", "splink"]].copy()
            spemp_cols = df_spEmp[["ID_t", "splink", "ts23901", "ts23223_g1"]].drop_duplicates(
                subset=["ID_t", "splink"])
            bio_merged = bio_wave.merge(spemp_cols, on=["ID_t", "splink"], how="left").drop_duplicates(subset=["ID_t"])

            df = df.merge(bio_merged[["ID_t", "ts23901", "ts23223_g1"]], on="ID_t", how="left")
            st.write(f"Nach Biography + spEmp: n = {len(df)} | ts23901 vorhanden: {df['ts23901'].notna().sum()}")

            # 4. Basics an df mergen & Alter berechnen
            basics_cols = df_basics[["ID_t", "t70000y", "tx28101", "tx29003"]].drop_duplicates(subset=["ID_t"])
            df = df.merge(basics_cols, on="ID_t", how="left")
            st.write(f"Nach Basics: n = {len(df)}")

            survey_year = df["tx8601y"].where(df["tx8601y"] > 0, np.nan).fillna(df["wave"].map(WAVE_YEARS))
            birth_year = df["t70000y"].where(df["t70000y"] > 0, np.nan)
            df["Alter"] = survey_year - birth_year

            # 5. Umbenennen
            return df.rename(
                columns={
                    "t700001": "Geschlecht",
                    "t514001": "Zufriedenheit_Leben",
                    "t514003": "Zufriedenheit_Gesundheit",
                    "tx28101": "Schulabschluss",
                    "ts23901": "erwerbstaetig",
                    "ts23223_g1": "Wochenstunden_Arbeit",
                    "tx29003": "Muttersprache_deutsch",
                }
            )


            # # 1. Basis: CohortProfile für die gewünschte Welle
            # df = df_profile.loc[df_profile["wave"] == wave, ["ID_t", "wave", "tx8601y"]].copy()
            # st.write(f"Start CohortProfile (Welle {wave}): n = {len(df)}")
            #
            # # 2. Spell-Daten (spEmp) an Biography (für die Welle) und dann an df mergen
            # bio_wave = df_biography.loc[df_biography["wave"] == wave, ["ID_t", "splink"]].copy()
            # spemp_cols = df_spEmp[["ID_t", "splink", "ts23901", "ts23223_g1"]].drop_duplicates(["ID_t", "splink"])
            # bio_merged = bio_wave.merge(spemp_cols, on=["ID_t", "splink"], how="left")
            # bio_merged = bio_merged.drop_duplicates(subset=["ID_t"])
            #
            # df = df.merge(bio_merged[["ID_t", "ts23901", "ts23223_g1"]], on="ID_t", how="left")
            # st.write(f"Nach Biography + spEmp: n = {len(df)} | ts23901 vorhanden: {df['ts23901'].notna().sum()}")
            #
            # # 3. pTarget für die Welle an df mergen
            # target_cols = ["ID_t", target_var, "t700001", "t514001", "t514003"]
            # target_wave = df_target.loc[df_target["wave"] == wave, target_cols].drop_duplicates(subset=["ID_t"])
            # df = df.merge(target_wave, on="ID_t", how="left")
            # st.write(f"Nach pTarget: n = {len(df)} | {target_var} vorhanden: {df[target_var].notna().sum()}")
            #
            # # 4. Basics an df mergen & Alter berechnen
            # basics_cols = df_basics[["ID_t", "t70000y", "tx28101", "tx29003"]].drop_duplicates(subset=["ID_t"])
            # df = df.merge(basics_cols, on="ID_t", how="left")
            # st.write(f"Nach Basics: n = {len(df)}")
            #
            # valid_survey_year = df["tx8601y"].where(df["tx8601y"] > 0, np.nan)
            # survey_year = valid_survey_year.fillna(df["wave"].map(WAVE_YEARS))
            # valid_birth_year = df["t70000y"].where(df["t70000y"] > 0, np.nan)
            # df["Alter"] = survey_year - valid_birth_year
            #
            # # 5. Umbenennen
            # df = df.rename(
            #     columns={
            #         "t700001": "Geschlecht",
            #         "t514001": "Zufriedenheit_Leben",
            #         "t514003": "Zufriedenheit_Gesundheit",
            #         "tx28101": "Schulabschluss",
            #         "ts23901": "erwerbstaetig",
            #         "ts23223_g1": "Wochenstunden_Arbeit",
            #         "tx29003": "Muttersprache_deutsch",
            #     }
            # )
            #
            # return df



        def filter_target_base(df: pd.DataFrame, target_var: str, missing_codes: list[int] = [-97, -98]) -> pd.DataFrame:
            """Filtert die Grundgesamtheit: nur gültige Zielwerte und echte Missings (-97/-98)."""
            valid_mask = (df[target_var] >= 0) | (df[target_var].isin(missing_codes))
            return df[valid_mask].copy()

        def clean_covariates(df: pd.DataFrame, covariate_cols: list[str]) -> pd.DataFrame:
            """Ersetzt alle negativen NEPS-Missing-Codes in Kovariaten durch NaN."""
            cleaned = df.copy()
            for col in covariate_cols:
                cleaned[col] = cleaned[col].where(cleaned[col] >= 0, np.nan)
            return cleaned

        def calc_missing_rate(
                df: pd.DataFrame,
                target_col: str,
                missing_codes: list[int] = [-97, -98],
        ) -> tuple[int, int, float]:
            """Berechnet Missing-Anzahl (-97/-98), Gesamtzeilen und Missing-Quote in Prozent."""
            mask = create_indicator(df, target_col, missing_codes)
            missing_count = int(mask.sum())
            total_count = len(df)
            missing_pct = (missing_count / total_count * 100) if total_count > 0 else 0.0
            return missing_count, total_count, missing_pct

        def log_missing_rates(
                df: pd.DataFrame,
                target_cols: list[str],
                missing_codes: list[int] = [-97, -98],
        ) -> None:
            """Gibt die Missing-Quoten für mehrere Zielvariablen in Streamlit aus."""
            for col in target_cols:
                missing_count, total_count, missing_pct = calc_missing_rate(df, col, missing_codes)
                st.write(f"{col}: {missing_count} / {total_count} ({missing_pct:.1f} % Missing)")


        def create_indicator(df,target_var: str, indicator_col: str, missing_codes: list[int] = [-97, -98]) -> None:
            """Erstellt eine dichotome Ausfallvariable (1 = Missing, 0 = Beobachtet)."""
            df[indicator_col] = df[target_var].isin(missing_codes).astype(int)


        def t_test(df, feature_var, indicator_col):
            """Führt den Welch-t-Test auf einer metrischen Variable durch."""
            valid_df = df.dropna(subset=[feature_var, indicator_col])
            obs = valid_df[valid_df[indicator_col] == 0][feature_var]
            miss = valid_df[valid_df[indicator_col] == 1][feature_var]
            t_stat, p_val = stats.ttest_ind(obs, miss, equal_var=False)
            return obs, miss, t_stat, p_val

        def display_t_test_results(df, feature_var: str, indicator_col: str, target_label) -> None:
            """Gibt die Ergebnisse des t-Tests in Streamlit aus."""
            obs, miss, t_stat, p_val = t_test(df, feature_var, indicator_col)

            st.write(f"### t-Test: {feature_var} nach Missing-Status {target_label}:")
            st.write(
                f"Gruppe {target_label} vorhanden (0): n = {len(obs)} (Mittelwert {feature_var}: {obs.mean():.2f})"
            )
            st.write(
                f"Gruppe {target_label} fehlend (1): n = {len(miss)} (Mittelwert {feature_var}: {miss.mean():.2f})"
            )
            #st.write(f"Missing-Anteil: {len(miss)/len(obs)*100:.2f}%")
            st.write(f"t-Statistik: {t_stat:.4f}, p-Wert: {p_val:.4f}")


        def create_cross_tab(df, cat_var: str, indicator_col: str):
            return pd.crosstab(df[cat_var], df[indicator_col])

        def chi_squared(df_with_indicator_col, target_var: str, indicator_col: str):
            cross_tab = create_cross_tab(df_with_indicator_col, target_var, indicator_col)
            chi2, p_val, dof, _ = stats.chi2_contingency(cross_tab)
            return chi2, p_val, dof

        def display_chi_squared_results(df_with_indicator_col, target_var: str, indicator_col: str):
            chi2, p_val, dof = chi_squared(df_with_indicator_col, target_var, indicator_col)
            st.write(f"### Chi²-Unabhängigkeitstest für Kovariable {target_var}:")
            st.write(f"Chi²-Statistik: {chi2:.4f}")
            st.write(f"Freiheitsgrade (dof): {dof}")
            st.write(f"p-Wert: {p_val:.4f}")

        def cramers_v(df_with_indicator_col, target_var, indicator_col: str):
            cross_tab = create_cross_tab(df_with_indicator_col, target_var, indicator_col)
            chi2, p_val, dof, _ = stats.chi2_contingency(cross_tab)
            k = len(cross_tab)
            m = len(cross_tab.columns)
            n = cross_tab.values.sum()
            denom = n * min(k - 1, m - 1)
            v = np.sqrt(chi2 / denom) if denom > 0 else 0.0
            return v, p_val,

        def display_Cramers_V_results(df_with_indicator_col, target_var, indicator_col: str):
            v, p_val = cramers_v(df_with_indicator_col, target_var, indicator_col)
            st.write(f"### Cramers V für Kovariable {target_var}:")
            st.write(f"p-Wert: {p_val:.4f}")
            st.write(f"Cramers V: {v:.4f}")

        def cluster_variable(s: pd.Series) -> pd.Series:
            """Clustert eine Variable dynamisch anhand der Anzahl vorhandener Ausprägungen."""
            n_unique = s.nunique(dropna=True)

            if n_unique <= 3:
                return s
            n_clusters = 2 if n_unique <= 6 else 3

            clustered = pd.qcut(s, q=n_clusters, labels=False, duplicates="drop")
            return clustered.add(1)

        def cluster_schulabschluss(s: pd.Series) -> pd.Series:
            """Gruppiert Schulabschlüsse in 3 fachliche Stufen (1: 0-2, 2: 3-4, 3: 5-8)."""
            bins = [-np.inf, 2, 4, np.inf]
            return pd.cut(s, bins=bins, labels=[1, 2, 3], right=True)


        def create_boxplot(
                df: pd.DataFrame,
                feature_var: str,
                indicator_col: str,
                target_label: str,
                feature_label: str = "Alter (in Jahren)",
        ):
            """Erstellt einen Boxplot der Altersverteilung getrennt nach Missing-Status der Zielvariable."""
            plot_df = df[[feature_var, indicator_col]].dropna().copy()
            plot_df["Status"] = plot_df[indicator_col].map(
                {
                    0: f"{target_label} vorhanden (0)",
                    1: f"{target_label} fehlend (1)",
                }
            )

            fig, ax = plt.subplots(figsize=(6, 4))
            sns.boxplot(
                data=plot_df,
                x="Status",
                y=feature_var,
                ax=ax,
                showmeans=True,
                meanprops={
                    "marker": "D",
                    "markerfacecolor": "white",
                    "markeredgecolor": "black",
                },
            )
            ax.set_title(f"Missings bei {target_label} nach {feature_label}")
            ax.set_xlabel("")
            ax.set_ylabel(feature_label)
            plt.tight_layout()
            return fig

        def display_boxplot(
                df: pd.DataFrame,
                feature_var: str,
                indicator_col: str,
                target_label: str,
                feature_label: str = "Alter (in Jahren)",
        ) -> None:
            """Zeigt den Boxplot in Streamlit an."""
            fig = create_boxplot(
                df, feature_var, indicator_col, target_label, feature_label
            )
            st.pyplot(fig)

        def create_categorical_missing_plot(
                df: pd.DataFrame,
                cat_var: str,
                indicator_col: str,
                target_label: str,
                cat_label: str,
        ):
            """Plottet Missing-Rate (in %) je Kategorie inkl. Fallzahl n."""
            plot_df = df[[cat_var, indicator_col]].dropna().copy()
            summary = (
                plot_df.groupby(cat_var)[indicator_col]
                .agg(rate=lambda s: s.mean() * 100, count="count")
                .reset_index()
            )

            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(
                summary[cat_var].astype(str), summary["rate"], color="#4C72B0"
            )

            # Prozentwert und Fallzahl (n) direkt über den Balken anzeigen
            for bar, (_, row) in zip(bars, summary.iterrows()):
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    height + 0.3,
                    f"{height:.1f}%\n(n={int(row['count'])})",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

            ax.set_ylim(0, summary["rate"].max() * 1.25 + 1)
            ax.set_title(f"Missing-Anteil bei {target_label} nach {cat_label}")
            ax.set_xlabel(cat_label)
            ax.set_ylabel("Missing-Anteil in %")
            plt.tight_layout()
            return fig

        def display_categorical_missing_plot(
                df: pd.DataFrame,
                cat_var: str,
                indicator_col: str,
                target_label: str,
                cat_label: str,
        ) -> None:
            """Zeigt das Balkendiagramm für kategoriale Variablen in Streamlit an."""
            fig = create_categorical_missing_plot(
                df, cat_var, indicator_col, target_label, cat_label
            )
            st.pyplot(fig)


        def run_multivariate_missing_check(
                df: pd.DataFrame,
                indicator_col: str,
                numeric_cols: list[str],
                categorical_cols: list[str],
                target_label: str,
        ) -> None:
            x = df[numeric_cols + categorical_cols]
            y = df[indicator_col]

            # Stratifizierter Split, damit in Train und Test gleich viele Missings (~7%) liegen
            x_train, x_test, y_train, y_test = train_test_split(
                x, y, test_size=0.3, stratify=y, random_state=42
            )

            # Vorverarbeitung: Zahlen auffüllen & skalieren, Kategorien per One-Hot kodieren
            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric_cols),
                    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                          OneHotEncoder(drop="first", handle_unknown="ignore")), categorical_cols),
                ]
            )

            # 1. Logit-Modell
            logit_model = make_pipeline(
                preprocessor,
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
            )
            logit_model.fit(x_train, y_train)
            logit_probs = logit_model.predict_proba(x_test)[:, 1]
            logit_auc = roc_auc_score(y_test, logit_probs)

            rf_model = make_pipeline(
                preprocessor,
                RandomForestClassifier(n_estimators=200, max_depth=4, class_weight="balanced", random_state=42),
            )
            rf_model.fit(x_train, y_train)
            rf_probs = rf_model.predict_proba(x_test)[:, 1]
            rf_auc = roc_auc_score(y_test, rf_probs)

            # Ausgabe ROC-AUC
            st.subheader(f"Multivariater Vergleich ({target_label})")
            st.write(f"**Logit ROC-AUC:** {logit_auc:.3f}")
            st.write(f"**Random Forest ROC-AUC:** {rf_auc:.3f}")

            # Konfusionsmatrizen nebeneinander
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            ConfusionMatrixDisplay.from_estimator(
                logit_model, x_test, y_test, display_labels=["Vorhanden", "Fehlend"], cmap="Blues", ax=axes[0],
                colorbar=False
            )
            axes[0].set_title(f"Logit (AUC = {logit_auc:.2f})")

            ConfusionMatrixDisplay.from_estimator(
                rf_model, x_test, y_test, display_labels=["Vorhanden", "Fehlend"], cmap="Blues", ax=axes[1],
                colorbar=False
            )
            axes[1].set_title(f"Random Forest (AUC = {rf_auc:.2f})")

            plt.tight_layout()
            st.pyplot(fig)

        def show_school_missing_counts(df: pd.DataFrame, indicator_col: str,
                                       school_col: str = "Schulabschluss") -> None:
            """Zeigt pro Schulabschluss-Kategorie, wie viele Fälle und wie viele Missings (1) vorliegen."""
            tab = pd.crosstab(df[school_col].fillna(-1), df[indicator_col].fillna(-1))
            st.write("Kreuztabelle Schulabschluss vs. Missing-Indikator:")
            st.dataframe(tab)

        def run_logit_clean(
                df: pd.DataFrame,
                indicator_col: str,
                numeric_cols: list[str],
                categorical_cols: list[str],
        ) -> None:
            """Schätzt Logit mit Odds Ratios und fängt Trennungs-/Konvergenzprobleme sauber ab."""
            cols = [indicator_col] + numeric_cols + categorical_cols
            data = df[cols].dropna().copy()

            cat_terms = [f"C({c})" for c in categorical_cols]
            formula = f"{indicator_col} ~ " + " + ".join(numeric_cols + cat_terms)
            model = smf.logit(formula=formula, data=data).fit(disp=False, maxiter=200)

            or_df = pd.DataFrame({
                "Odds_Ratio": np.exp(model.params),
                "CI_unten": np.exp(model.conf_int()[0]),
                "CI_oben": np.exp(model.conf_int()[1]),
                "p_Wert": model.pvalues,
            })

            # Extremwerte durch Separation kenntlich machen, damit sie nicht verzerren
            or_df["Auffaellig_Separation"] = (or_df["Odds_Ratio"] > 100) | (or_df["Odds_Ratio"] < 0.01)
            st.write(f"**n = {int(model.nobs)} | Gesamtmodell LLR p-Wert = {model.llr_pvalue:.4f}**")
            st.dataframe(or_df.round(4))


        def run_missing_analysis(title: str, target_var: str, wave = 10, missing_codes: list[int] = [-97, -98]) -> None:
            """Führt die komplette Missing-Analyse für eine Zielvariable aus."""
            st.write(f"### {title}:")
            df = create_dataframe(target_var, title, wave)
            st.write("1. Nach create_dataframe (p-target):", len(df))


            # Grundgesamtheit auf Zielvariable filtern & Kovariaten bereinigen
            df = filter_target_base(df,target_var, missing_codes)
            st.write("2. Nach filter_target_base (gültiges Einkommen + -97/-98):", len(df))

            #df_missings = create_indicator(df, target_var, missing_codes)


            covariates = ["Geschlecht", "Zufriedenheit_Leben", "Zufriedenheit_Gesundheit", "Alter", "Schulabschluss", "erwerbstaetig", "Wochenstunden_Arbeit", "Muttersprache_deutsch"]
            df = clean_covariates(df, covariates)
            # for col in ["Zufriedenheit_Leben", "Zufriedenheit_Gesundheit"]:
            #      df[f"{col}_cluster"] = cluster_variable(df[col])
            df["Schulabschluss_cluster"] = cluster_schulabschluss(df["Schulabschluss"])
            st.write(df)
            #st.write("3. Gültige Alterswerte (nicht NaN):", df["Alter"].notna().sum())

            # Indikator & t-Test für Alter
            indicator = f"missing_{target_var}"
            create_indicator(df, target_var, indicator, missing_codes)
            display_t_test_results(df, "Alter", indicator, title)
            display_boxplot(df, "Alter", indicator, title)
            display_t_test_results(df, "Wochenstunden_Arbeit", indicator, title)
            display_boxplot(df, "Wochenstunden_Arbeit", indicator, title, "Arbeitsstunden_Woche")
            display_t_test_results(df, "Zufriedenheit_Leben", indicator, title)
            display_boxplot(df, "Zufriedenheit_Leben", indicator, title, "Lebenszufriednheit")


            st.write("Verteilung Indikator (0=vorhanden, 1=fehlend):", df[indicator].value_counts())
            # Chi²-Tests (clean_covariates hat negative Codes bereits zu NaN gemacht!)
            categorial_cov = ["Geschlecht", "Zufriedenheit_Leben", "Zufriedenheit_Gesundheit", "Schulabschluss_cluster", "erwerbstaetig", "Muttersprache_deutsch"]
            for cov in categorial_cov:
                label = cov.replace("_", " ")
                display_chi_squared_results(df, cov, indicator)
                display_Cramers_V_results(df, cov, indicator)
                st.dataframe(create_cross_tab(df, cov, indicator))
                display_categorical_missing_plot(df, cov, indicator, title, label)

            numeric_cols = ["Alter", "Zufriedenheit_Leben", "Zufriedenheit_Gesundheit"]
            categorical_cols = ["Geschlecht", "Schulabschluss_cluster", "erwerbstaetig"]

            run_multivariate_missing_check(
                df=df,
                indicator_col=indicator,
                numeric_cols=numeric_cols,
                categorical_cols=categorical_cols,
                target_label= title
            )

            show_school_missing_counts(df, indicator, "Schulabschluss")

            run_logit_clean(
                df=df,
                indicator_col=indicator,
                numeric_cols=numeric_cols,
                categorical_cols=categorical_cols
            )

        run_missing_analysis("Einkommen","t510010", 7)
        run_missing_analysis("Körpergewicht","t520000", 7)

        # d = df_basics["tx29000"]

        # st.write(f"jüngster Teilnehmer in SC6: {min(d)}")

        #df_competencies_ = df_target["t29004"]
        #st.write(df_competencies_.head())




    def render(self) -> None:
        st.title("Datenanalysen")
        data = self.load_all_datasets()

        if data:
            self.run_my_analyses(data)
