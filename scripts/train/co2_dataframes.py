# %%
from pathlib import Path
import pandas as pd
import os

class co2_dataframes:
    BASE_DIR = Path(__file__).resolve().parent.parent.parent
    DATA_DIR = BASE_DIR / "data"
    ANNUAL_CO2_FILE = DATA_DIR / "annual_co2.csv"
    CUMULATIVE_CO2_FILE = DATA_DIR / "cumulative_co2.csv"
    TEMPERATURE_ANOMALY_FILE = DATA_DIR / "temperature_anomaly.csv"

    def __init__(self):
        # Data is imported automatically when missing
        self.ensure_data_exists()

        # Create dataframes for annual (a_co2) and cumulative CO2 (c_co2)
        self.df_a_co2 = pd.read_csv(self.ANNUAL_CO2_FILE)
        self.df_c_co2 = pd.read_csv(self.CUMULATIVE_CO2_FILE)
        self.df_temp = pd.read_csv(self.TEMPERATURE_ANOMALY_FILE)

        self.df_a_co2 = self.append_entity_numeric_code(self.df_a_co2)
        self.df_c_co2 = self.append_entity_numeric_code(self.df_c_co2)

    def ensure_data_exists(self):
        if os.path.exists(self.ANNUAL_CO2_FILE) and os.path.exists(self.CUMULATIVE_CO2_FILE) and os.path.exists(self.TEMPERATURE_ANOMALY_FILE):
            return

        # Fetch the data
        # Source: https://ourworldindata.org/co2-emissions
        cumulative_co2_url = "https://ourworldindata.org/grapher/cumulative-co-emissions.csv?v=1&csvType=full&useColumnShortNames=true"
        annual_co2_url = "https://ourworldindata.org/grapher/annual-co2-emissions-per-country.csv?v=1&csvType=full&useColumnShortNames=true"
        temperature_anomaly_url = "https://ourworldindata.org/grapher/temperature-anomaly.csv?v=1&csvType=full&useColumnShortNames=true"

        df_cumulative = pd.read_csv(cumulative_co2_url, storage_options = {'User-Agent': 'Our World In Data data fetch/1.0'})
        df_cumulative.to_csv(self.DATA_DIR / "cumulative_co2.csv", index=False)

        df_annual = pd.read_csv(annual_co2_url, storage_options = {'User-Agent': 'Our World In Data data fetch/1.0'})
        df_annual.to_csv(self.DATA_DIR / "annual_co2.csv", index=False)

        df_temp = pd.read_csv(temperature_anomaly_url, storage_options = {'User-Agent': 'Our World In Data data fetch/1.0'})
        df_temp.to_csv(self.DATA_DIR / "temperature_anomaly.csv", index=False)

    # Merge annual and cumulative CO2 dataframes
    def create_combined_df(self):
        df_a_co2 = pd.read_csv(self.ANNUAL_CO2_FILE)
        df_c_co2 = pd.read_csv(self.CUMULATIVE_CO2_FILE)
        df_temp = pd.read_csv(self.TEMPERATURE_ANOMALY_FILE)

        self.df_combined = pd.merge(df_a_co2, df_c_co2, on=["year","entity","code"], how="right")
        self.df_combined = pd.merge(self.df_combined, df_temp, on=["year","entity","code"], how="right")

    # Allows for entity to be used as a feature in the model
    def append_entity_numeric_code(self, df):
        df["entity_numeric_code"] = df["entity"].factorize()[0]
        return df

    def clean_data(self):
        self.df_a_co2 = self.df_a_co2.dropna(subset=["year", "emissions_total"])
        self.df_c_co2 = self.df_c_co2.dropna(subset=["year", "cumulative_emissions_total"])
        self.df_temp = self.df_temp.dropna(subset=["year", "near_surface_temperature_anomaly"])

    def set_primary_df(self, df, entity_filter = None, year_from = None):
        print(f"Setting primary dataframe")
        self.df = df.copy().sort_values("year").reset_index(drop=True)

        if entity_filter is not None:
            self.df = self.filtered_by_entity(self.df, entity_filter)

        if year_from is not None:
            self.df = self.filtered_by_year_from(self.df, year_from)

    def filtered_by_entity(self, df, entity_filter):
        print(f"Filtering by entity: {entity_filter}")
        return df[df["entity"] == entity_filter]

    def filtered_by_year_from(self, df, year_from):
        print(f"Filtering by year from: {year_from}")
        return df[df["year"] >= year_from]

# %%
