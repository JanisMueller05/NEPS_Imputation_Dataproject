from pathlib import Path

import pandas as pd
import numpy as np
import pyreadstat
import streamlit as st
import statistics

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error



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
        #row_limit=15000
    )
    return df


class Imputations:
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
                ("ID_t", "wave", "t510010", "t520000", "t520001", "t700001", "t514001", "t510011_g1", "t527040", "t514002", "t514003", "t514009", "t525206", "t527101", "t527017", "t514600", "t514602", "t700020", "t700101_g1", "t733004", "t741001"),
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
            "suf_target_competencies": (
                self.suf_dir / r"Stata14\SC6_xTargetCompetencies_D_17-0-0.dta",
                ("ID_t", "maa9_sc1", "rea5_sc1")
            )
        }

        datasets: dict[str, pd.DataFrame] = {}
        for key, (path, cols) in file_cols.items():
            df = load_stata_cols(path, cols)
            if not df.empty:
                datasets[key] = df
        return datasets

    def run_imputations(self, data: dict[str, pd.DataFrame]) -> None:

        st.subheader("Ergebnisse")

        df_target = data["suf_target"]
        df_basics = data["suf_basics"]
        df_profile = data["suf_profile"]
        # df_competencies = data["suf_competencies"]
        df_spEmp = data["suf_spEmp"]
        df_biography = data["suf_biography"]
        # df_unemp = data["suf_unemp"]
        df_target_competencies = data["suf_target_competencies"]
        WAVE_YEARS = {
            1: 2007, 2: 2009, 3: 2010, 4: 2011, 5: 2012, 6: 2013,
            7: 2014, 8: 2015, 9: 2016, 10: 2017, 11: 2018, 12: 2019,
            13: 2020, 14: 2021, 15: 2022, 16: 2023, 17: 2024,
        }

        def create_dataframe(wave: int) -> pd.DataFrame:
            # Basis: pTarget für die gewünschte Welle
            target_cols = ["ID_t", "wave", "t520000", "t510010", "t510011_g1", "t520001", "t700001", "t514001", "t514002", "t514003", "t514009", "t525206", "t527040", "t527101", "t527017", "t514600", "t514602", "t700020", "t700101_g1", "t733004", "t741001"]
            df = df_target.loc[df_target["wave"] == wave, target_cols].drop_duplicates(subset=["ID_t"]).copy()
            #st.write(f"Start pTarget (Welle {wave}): n = {len(df)}")

            # CohortProfile an df mergen
            profile_w = df_profile.loc[df_profile["wave"] == wave, ["ID_t", "tx8601y"]].drop_duplicates(subset=["ID_t"])
            df = df.merge(profile_w, on="ID_t", how="left")
            #st.write(f"Nach CohortProfile: n = {len(df)} | tx8601y vorhanden: {df['tx8601y'].notna().sum()}")

            # Spell-Daten (spEmp) an Biography und dann an df mergen
            bio_wave = df_biography.loc[df_biography["wave"] == wave, ["ID_t", "splink"]].copy()
            spemp_cols = df_spEmp[["ID_t", "splink", "ts23901", "ts23223_g1"]].drop_duplicates(
                subset=["ID_t", "splink"])
            bio_merged = bio_wave.merge(spemp_cols, on=["ID_t", "splink"], how="left").drop_duplicates(subset=["ID_t"])

            df = df.merge(bio_merged[["ID_t", "ts23901", "ts23223_g1"]], on="ID_t", how="left")
            #st.write(f"Nach Biography + spEmp: n = {len(df)} | ts23901 vorhanden: {df['ts23901'].notna().sum()}")

            # Basics an df mergen & Alter berechnen
            basics_cols = df_basics[["ID_t", "t70000y", "tx28101", "tx29003"]].drop_duplicates(subset=["ID_t"])
            df = df.merge(basics_cols, on="ID_t", how="left")
            #st.write(f"Nach Basics: n = {len(df)}")

            survey_year = df["tx8601y"].where(df["tx8601y"] > 0, np.nan).fillna(df["wave"].map(WAVE_YEARS))
            birth_year = df["t70000y"].where(df["t70000y"] > 0, np.nan)
            df["Alter"] = survey_year - birth_year

            # TargetCompetencies an df mergen
            df = df.merge(df_target_competencies, on="ID_t", how="left")

            #df.rename(columns={target_var: target_name}, inplace=True)

            #st.write(df)
            return df

        #target_var = "t510010"
        #target_name = "Gewicht"
        #wave = 7
        #df_basic = create_dataframe("t520000", wave)
        #st.write(df)
        #t510010



        # Funktionen

        def get_valid_target(df: pd.DataFrame, target_name: str) -> pd.Series:
            """Gibt gültige Zielwerte (> 0) ohne NaN zurück."""
            return df[target_name].where(df[target_name] > 0, np.nan).dropna()

        def get_missing_target(df: pd.DataFrame, target_name: str, missing_codes: list[int] = [-97, -98]) -> pd.Series:
            """Gibt echte Missing-Fälle (-97/-98) der Zielvariable zurück."""
            return df[target_name].where(df[target_name].isin(missing_codes), np.nan).dropna()

        def get_missing_target_mask(
                df: pd.DataFrame,
                target_var: str,
                missing_codes: list[int] = [-97, -98],
        ) -> pd.Series:
            """Erstellt eine Boolean-Maske für Zeilen mit echten Missing-Codes (-97/-98)."""
            return df[target_var].isin(missing_codes)

        def split_target_data(
                valid_series: pd.Series,
                test_size: float = 0.2,
                random_state: int = 42,
        ) -> tuple[pd.Series, pd.Series]:
            """Teilt gültige Zielwerte in Train- und Validation-Daten auf."""
            return train_test_split(valid_series, test_size=test_size, random_state=random_state)

        def get_train_baseline(train_series: pd.Series) -> tuple[float, float]:
            """Berechnet Median und Mittelwert ausschließlich auf den Trainingsdaten."""
            return float(train_series.median()), float(train_series.mean())

        def calc_mae(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
            """Berechnet den Mean Absolute Error (MAE)."""
            return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))

        def calc_rmse(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> float:
            """Berechnet den Root Mean Squared Error (RMSE)."""
            return float(np.sqrt(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2)))

        def replace_negatives_with_nan(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
            """Ersetzt Werte kleiner 0 in den angegebenen Spalten durch NaN."""
            cleaned = df.copy()
            for col in cols:
                cleaned[col] = cleaned[col].where(cleaned[col] >= 0, np.nan)
            return cleaned

        def encode_train_test_col(
                x_train: pd.DataFrame,
                x_test: pd.DataFrame,
                x_missing: pd.DataFrame,
                col: str,
        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            """Ersetzt eine kategoriale Spalte in Train, Test und Missing durch One-Hot-Spalten."""
            encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
            train_enc = encoder.fit_transform(x_train[[col]])
            test_enc = encoder.transform(x_test[[col]])
            missing_enc = encoder.transform(x_missing[[col]])
            col_names = encoder.get_feature_names_out([col])

            train_df = pd.DataFrame(train_enc, columns=col_names, index=x_train.index)
            test_df = pd.DataFrame(test_enc, columns=col_names, index=x_test.index)
            missing_df = pd.DataFrame(missing_enc, columns=col_names, index=x_missing.index)

            x_train_out = pd.concat([x_train.drop(columns=[col]), train_df], axis=1)
            x_test_out = pd.concat([x_test.drop(columns=[col]), test_df], axis=1)
            x_missing_out = pd.concat([x_missing.drop(columns=[col]), missing_df], axis=1)
            return x_train_out, x_test_out, x_missing_out

        def encode_cat_cols(
                x_train: pd.DataFrame,
                x_test: pd.DataFrame,
                x_missing: pd.DataFrame,
                cat_cols: list[str],
        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            """Kodiert mehrere kategoriale Spalten nacheinander per One-Hot-Encoding."""
            train_out, test_out, missing_out = x_train.copy(), x_test.copy(), x_missing.copy()
            for col in cat_cols:
                if col in train_out.columns:
                    train_out, test_out, missing_out = encode_train_test_col(train_out, test_out, missing_out, col)
            return train_out, test_out, missing_out

        def split_xy(
                df: pd.DataFrame,
                feature_cols: list[str],
                target_col: str,
                test_size: float = 0.2,
                random_state: int = 42,
        ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
            """Teilt gültige Zeilen in x_train, x_test, y_train und y_test auf."""
            observed = df.loc[df[target_col] > 0, feature_cols + [target_col]].dropna(subset=[target_col])
            x = observed[feature_cols]
            y = observed[target_col]
            return train_test_split(x, y, test_size=test_size, random_state=random_state)

        def fit_feature_imputer(x_train: pd.DataFrame) -> SimpleImputer:
            """Passt einen Median-Imputer ausschließlich auf x_train an."""
            imputer = SimpleImputer()
            imputer.fit(x_train)
            return imputer

        def transform_features(imputer: SimpleImputer, x: pd.DataFrame) -> pd.DataFrame:
            """Wendet einen bereits angepassten Imputer auf einen Feature-DataFrame an."""
            transformed = imputer.transform(x)
            return pd.DataFrame(transformed, columns=x.columns, index=x.index)

        def impute_features_median(x_train: pd.DataFrame, x_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
            """Füllt fehlende Werte in x anhand des Medians aus x_train auf."""
            imputer = fit_feature_imputer(x_train)
            return transform_features(imputer, x_train), transform_features(imputer, x_test)

        def fit_rf(x_train: pd.DataFrame, y_train: pd.Series, n_estimators: int = 100,
                   random_state: int = 42) -> RandomForestRegressor:
            """Trainiert einen RandomForestRegressor."""
            model = RandomForestRegressor(n_estimators=n_estimators, random_state=random_state, n_jobs=-1)
            model.fit(x_train, y_train)
            return model

        def predict_rf(model: RandomForestRegressor, x_test: pd.DataFrame) -> np.ndarray:
            """Erzeugt Vorhersagen für x_test."""
            return model.predict(x_test)

        def write_imputed_target(
                df: pd.DataFrame,
                target_var: str,
                mask: pd.Series,
                imputed_values: pd.Series | list[float],
        ) -> pd.DataFrame:
            """Gibt eine Kopie von df zurück, in der nur die maskierten Zeilen imputiert sind."""
            df_out = df.copy()
            mask_index = df_out.index[mask]
            if len(mask_index) != len(imputed_values):
                raise ValueError("Anzahl der imputierten Werte passt nicht zur Maske.")

            values_series = pd.Series(imputed_values, index=mask_index, dtype="float64")
            df_out[target_var] = df_out[target_var].astype("float64")  # wichtig damit nachkommastellen nicht abgeschnitten werden und keine dtype error
            df_out.loc[mask, target_var] = values_series
            return df_out

        def get_clean_comptetence_values(
                df: pd.DataFrame,
                target_vars: list [str]
        ):
            for col in target_vars:
                df[col] = df[col].where(df[col] >= -5, np.nan)
            return df


        def merge_wave4_weight_features(df_target_wave: pd.DataFrame) -> pd.DataFrame:
            """Merged Gewicht aus Welle 4 an den Zielwellen-DataFrame."""
            old_df = create_dataframe(wave=4)
            weight_col_old = (
                old_df[["ID_t", "t520000"]]
                .drop_duplicates(subset=["ID_t"])
                .rename(columns={"t520000": "t520000_w4"})
            )
            return df_target_wave.merge(
                weight_col_old, on="ID_t", how="left"
            )

        def log_baseline_metrics(df: pd.DataFrame, target_col: str, label: str) -> None:
            """Gibt Gültige, Missings sowie Median-/Mean-Baseline für eine Zielvariable aus."""
            valid_target = get_valid_target(df, target_col)
            missing_target = get_missing_target(df, target_col)
            train_target, val_target = split_target_data(valid_target)
            median_target, mean_target = get_train_baseline(train_target)

            st.write(f"**--- {label} ---**")
            st.write("Gültige Werte:", len(valid_target), "| Zu imputieren (-97/-98):", len(missing_target))
            st.write("Median (Train):", round(median_target, 2), "| Mean (Train):", round(mean_target, 2))
            st.write(
                "Baseline Median - MAE:", round(calc_mae(val_target, median_target), 2),
                "| RMSE:", round(calc_rmse(val_target, median_target), 2),
            )
            st.write(
                "Baseline Mean - MAE:", round(calc_mae(val_target, mean_target), 2),
                "| RMSE:", round(calc_rmse(val_target, mean_target), 2),
            )

        def build_prediction_comparison(y_test: pd.Series, y_pred: np.ndarray, n_rows: int = 10) -> pd.DataFrame:
            """Erstellt eine Vergleichstabelle aus echten Testwerten, RF-Vorhersage und Fehler."""
            comp = pd.DataFrame({
                "ist": np.asarray(y_test, dtype=float),
                "rf_vorhersage": np.asarray(y_pred, dtype=float),
            }, index=y_test.index)
            comp["abs_fehler"] = (comp["ist"] - comp["rf_vorhersage"]).abs()
            return comp.head(n_rows).round(2)

        def run_imputation(
                df: pd.DataFrame,
                target_col: str,
                num_cols: list[str],
                cat_cols: list[str],
                missing_codes: list[int] = [-97, -98],
        ) -> tuple[pd.DataFrame, float, float]:
            """Führt RF-Training, Bewertung und Imputation für eine Zielvariable aus."""

            feature_cols = num_cols + cat_cols
            missing_mask = get_missing_target_mask(df, target_col, missing_codes)
            df_prep = replace_negatives_with_nan(df, feature_cols)

            x_train, x_test, y_train, y_test = split_xy(df_prep, feature_cols, target_col)
            x_missing = df_prep.loc[missing_mask, feature_cols]

            x_train_enc, x_test_enc, x_missing_enc = encode_cat_cols(x_train, x_test, x_missing, cat_cols)
            imputer = fit_feature_imputer(x_train_enc)
            x_train_imp = transform_features(imputer, x_train_enc)
            x_test_imp = transform_features(imputer, x_test_enc)
            x_missing_imp = transform_features(imputer, x_missing_enc)

            model = fit_rf(x_train_imp, y_train)
            y_pred = predict_rf(model, x_test_imp)
            missing_pred = predict_rf(model, x_missing_imp)

            comparison = build_prediction_comparison(y_test, y_pred, 10)
            mae = calc_mae(y_test, y_pred)
            rmse = calc_rmse(y_test, y_pred)
            df_imputed = write_imputed_target(df, target_col, missing_mask, missing_pred)
            return df_imputed, mae, rmse, comparison

        def run_weight_imputation(
                df_basic: pd.DataFrame,
                extra_num_cols: list[str] | None = None,
                extra_cat_cols: list[str] | None = None

        ) -> tuple[pd.DataFrame, float, float]:
            """Bereitet Welle-4-Merkmale auf und imputiert das Gewicht (t520000)."""

            df_weight = merge_wave4_weight_features(df_basic)
            num_cols = ["t520001", "Alter", "t527101", "t510010", "t514001", "t514003", "maa9_sc1", "rea5_sc1", "t525206"]
            if extra_num_cols:
                num_cols = num_cols + extra_num_cols
            cat_cols = ["tx28101", "t700001", "t733004"]
            if extra_cat_cols:
                cat_cols = cat_cols + extra_cat_cols

            if not (extra_cat_cols or extra_num_cols):
                log_baseline_metrics(df_weight, "t520000", "Gewicht (t520000)")

            return run_imputation(df_weight, "t520000", num_cols, cat_cols)

        def run_income_imputation(
                df_basic: pd.DataFrame,
                extra_num_cols: list[str] | None = None,
                extra_cat_cols: list[str] | None = None
        ) -> tuple[pd.DataFrame, float, float]:
            """Imputiert das Einkommen (t510010) auf Basis des Wellen-DataFrames."""

            num_cols = ["t514001", "Alter", "t514002", "t514009", "ts23223_g1", "maa9_sc1", "rea5_sc1"]
            if extra_num_cols:
                num_cols = num_cols + extra_num_cols
            cat_cols = ["tx28101", "t700001", "ts23901", "tx29003"]
            if extra_cat_cols:
                cat_cols = cat_cols + extra_cat_cols

            if not (extra_cat_cols or extra_num_cols):
                log_baseline_metrics(df_basic, "t510010", "Einkommen (t510010)")
            return run_imputation(df_basic, "t510010", num_cols, cat_cols)

        wave = 7
        df_basic = create_dataframe(wave)
        st.write("Rohe Tabelle mit Missings (-97/-98) beim monatlichen Netto-Haushaltseinkommen (t510010) und Körpergewicht (t520000)")
        st.write(df_basic)
        st.write("Der Datensatz wird in Trainings- und Testdaten unterteilt. Zuerst werden Median und Mittelwert "
                "auf den Trainingsdaten bestimmt sowie der mittlere absolute Fehler (MAE) und die Wurzel des "
                "mittleren quadratischen Fehlers (RMSE) als Baseline berechnet. Anschließend wird ein Random "
                "Forest (RF) trainiert, um MAE und RMSE gegenüber Median und Mittelwert zu senken. Dabei "
                "kommen auch zusätzliche Hilfsvariablen zum Einsatz, die die Imputation verbessern sollen: "
                "beim Gewicht das Gewicht aus Welle 4 und beim Einkommen das kategorisierte Haushalts-Nettoeinkommen.")

        competencies_values = ["rea5_sc1", "maa9_sc1"]
        df_basic = get_clean_comptetence_values(df_basic, competencies_values)

        df_weight_imputed, weight_mae, weight_rmse, weight_comparison = run_weight_imputation(df_basic)
        st.write("Körpergewicht RF - MAE:", round(weight_mae, 2), "| RMSE:", round(weight_rmse, 2), "(Basicvariablen ohne relevante Variable)")
        st.write(weight_comparison)

        extra_num_cols_weight = ["t520000_w4"]
        df_weight_imputed, weight_mae, weight_rmse, weight_comparison = run_weight_imputation(df_basic, extra_num_cols_weight)
        st.write("Körpergewicht RF - MAE:", round(weight_mae, 2), "| RMSE:", round(weight_rmse, 2), "(Basicvariablen + relevante Variable)")
        st.write(weight_comparison)

        st.write("")
        st.write("Fertige Tabelle mit imputierten Gewichten eines Random Forrests:")
        st.write(df_weight_imputed)


        _, income_mae, income_rmse, income_comparison = run_income_imputation(df_basic)
        st.write("Einkommen RF - MAE:", round(income_mae, 2), "| RMSE:", round(income_rmse, 2), "(Basicvariablen ohne relevante Variable)")
        st.write(income_comparison)

        extra_num_cols_income = ["t510011_g1"]
        df_income_imputed, income_mae, income_rmse, income_comparison = run_income_imputation(df_basic, extra_num_cols_income)
        st.write("Einkommen RF - MAE:", round(income_mae, 2), "| RMSE:", round(income_rmse, 2), "(Basicvariablen + relevante Variable)")
        st.write(income_comparison)

        st.write("")
        st.write("Fertige Tabelle mit imputierten Einkommen eines Random Forrests:")
        st.write(df_income_imputed)




    def render(self) -> None:
        st.title("Imputationen im Vergleich")
        data = self.load_all_datasets()

        if data:
            self.run_imputations(data)