# %%
# Use during development to reload modules automatically
#%load_ext autoreload
#%autoreload 2

# %%
# Setup

from pathlib import Path
import plotly.express as px
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import PolynomialFeatures
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
#import sys
#sys.path.insert(0, str(Path.cwd() / "train"))

import co2_dataframes as co2_dataframes_module
import helpers as helpers_module

obj = co2_dataframes_module.co2_dataframes()
helpers = helpers_module.helpers()

OUTPUTS_DIR = Path.cwd().resolve().parent / "outputs"

# %%
# Inspect data
helpers.inspect_df(obj.df_a_co2, "Annual CO2")
helpers.inspect_df(obj.df_c_co2, "Cumulative CO2")
helpers.inspect_df(obj.df_temp, "Temperature Anomaly")

# %%
# Clean data
obj.clean_data()
helpers.inspect_df(obj.df_a_co2, "Annual CO2 after cleaning")
helpers.inspect_df(obj.df_c_co2, "Cumulative CO2 after cleaning")
helpers.inspect_df(obj.df_temp, "Temperature Anomaly after cleaning")

# %%
# Print unique entities and save for later translation
print("<><><><><> Annual CO2 unique entities <><><><><>")
for entity in obj.df_a_co2[["entity"]].drop_duplicates().values:
    print(f"{entity}")

print("<><><><><> Cumulative CO2 unique entities <><><><><>")
for entity in obj.df_c_co2[["entity"]].drop_duplicates().values:
    print(f"{entity}")

print("<><><><><> Temperature Anomaly unique entities <><><><><>")
for entity in obj.df_temp[["entity"]].drop_duplicates().values:
    print(f"{entity}")

# Note:
# There's both countries and groups, like "World", "Europe", "Europe (excl. EU-27)" in the CO2-data.
# The temperature anomaly data only has Northern/Southern Hemisphere and World
# So to be able to continue, we'll have to use "World"-entity only

# %%
# Create combined dataframe (merge the different dataframes into one)
obj.create_combined_df()
helpers.inspect_df(obj.df_combined, "Combined climate data")
# %%
# Set primary dataframe to "World"-only and from year 1850, from now on called "obj.df"
obj.set_primary_df(obj.df_combined, entity_filter="World", year_from=1850)

# Decide which years to show (predicted or not)
years_to_compare = pd.DataFrame({"year": np.arange(1850, 2061)})


# %% Inspect the combined dataframe
helpers.inspect_df(obj.df, "Combined climate data")

# %%
# Visualize combined climate data

# Emissions total
px.scatter(
    obj.df,
    x="year",
    y="emissions_total",
    title="Emissions total",
    labels={"year": "Year", "emissions_total": "Annual CO2 emissions"},
).show()

# Emissions total
px.scatter(
    obj.df,
    x="year",
    y="cumulative_emissions_total",
    title="Cumulative emissions total",
    labels={"year": "Year", "cumulative_emissions_total": "Cumulative CO2 emissions"},
).show()

# Emissions total
px.line(
    obj.df,
    x="year",
    y="near_surface_temperature_anomaly",
    title="Temperature anomaly",
    labels={"year": "Year", "near_surface_temperature_anomaly": "Temperature anomaly"},
).show()

# <><><><><> First part: Annual CO2 emissions <><><><><>
# %%
# Train using PolynomialFeatures and Ridge to find out which model is the best fit

# Combined dataset might be missing some values, so we drop these
df_a = obj.df.copy()
df_a = df_a.dropna(subset=["year", "emissions_total"])

X_train, X_test, y_train, y_test = train_test_split(
    df_a[["year"]], df_a["emissions_total"],
    test_size=0.2, random_state=42
)

# Model A (A=Annual emissions)
fig = px.scatter(
    df_a, x="year", y="emissions_total",
    title="Annual CO2 Emissions: Actual vs Predictions",
    labels={"emissions_total": "Annual CO2 emissions", "year": "Year"}
)

# Try with different polynomial degrees (2-6)
for degree in range(2, 7):
    model_test = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree),
        LinearRegression()
    )

    model_test.fit(X_train, y_train)

    print(f"\nPolynomial degree {degree}:")
    print("R-squared:", r2_score(y_test, model_test.predict(X_test))) # Coefficient of determination, the closer to 1 the better
    print("MAE:", mean_absolute_error(y_test, model_test.predict(X_test))) # Mean absolute error, the closer to 0 the better
    print("MSE:", mean_squared_error(y_test, model_test.predict(X_test))) # Mean squared error, the closer to 0 the better
    print("RMSE:", np.sqrt(mean_squared_error(y_test, model_test.predict(X_test)))) # Root mean squared error, the closer to 0 the better

    # Print predictions, including future predictions to see where the model is heading
    predictions = model_test.predict(years_to_compare)
    fig.add_scatter(
        x=years_to_compare["year"], y=predictions,
        mode="lines", name=f"Polynomial degree {degree}")

# Try also with Ridge

model_test = make_pipeline(
    StandardScaler(),
    PolynomialFeatures(5),
    Ridge(alpha=0.5, solver="auto")
)
model_test.fit(X_train, y_train)

print(f"\nRidge (alpha=0.5, solver='auto'):")
print("R-squared:", r2_score(y_test, model_test.predict(X_test)))
print("MAE:", mean_absolute_error(y_test, model_test.predict(X_test)))
print("MSE:", mean_squared_error(y_test, model_test.predict(X_test)))
print("RMSE:", np.sqrt(mean_squared_error(y_test, model_test.predict(X_test))))

predictions = model_test.predict(years_to_compare)
fig.add_scatter(
    x=years_to_compare["year"], y=predictions,
    mode="lines", name="Ridge (alpha=0.5, solver='auto')")

# Small adjustment to Ridge
model_test = make_pipeline(
    StandardScaler(),
    PolynomialFeatures(5),
    Ridge(alpha=1.0, solver="lbfgs", positive=True)
)
model_test.fit(X_train, y_train)

print(f"\nRidge (alpha=1.0, solver='lbfgs', positive=True):")
print("R-squared:", r2_score(y_test, model_test.predict(X_test)))
print("MAE:", mean_absolute_error(y_test, model_test.predict(X_test)))
print("MSE:", mean_squared_error(y_test, model_test.predict(X_test)))
print("RMSE:", np.sqrt(mean_squared_error(y_test, model_test.predict(X_test))))

predictions = model_test.predict(years_to_compare)
fig.add_scatter(
    x=years_to_compare["year"], y=predictions,
    mode="lines", name="Ridge (alpha=1.0, solver='lbfgs', positive=True)")


# Show fig with all models

fig.show()

# %%
# Train using all data

model_a_degree = 5 # Polynomial degree 5 is slightly better than Ridge 0.5

model_a = make_pipeline(
    StandardScaler(),
    PolynomialFeatures(model_a_degree),
    LinearRegression()
)
model_a.fit(df_a[["year"]], df_a["emissions_total"])

# %%
# Visualize predictions for annual CO2 emissions using the best model

predictions = model_a.predict(years_to_compare)
fig = px.scatter(df_a, x="year", y="emissions_total",
    title="Annual CO2 Emissions: Actual vs Predictions",
    labels={"emissions_total": "Annual CO2 emissions", "year": "Year"})
fig.add_scatter(
    x=years_to_compare["year"], y=predictions,
    mode="lines", name=f"Polynomial degree {model_a_degree}")
fig.show()

# %%
obj.df = years_to_compare.merge(obj.df, on="year", how="left")
obj.df[["entity", "code"]] = obj.df[["entity", "code"]].ffill().bfill()
obj.df["emissions_total_predicted"] = model_a.predict(obj.df[["year"]])
# We need emissions on all rows, so we fill na with predictions
obj.df["emissions_total"] = obj.df["emissions_total"].fillna(obj.df["emissions_total_predicted"])

# Print all rows (only 210 rows in total)
pd.set_option("display.max_rows", None)
print(obj.df[["year", "emissions_total", "emissions_total_predicted"]])

# <><><><><> Second part: Calculate cumulative CO2 emissions <><><><><>
# %%
# Inspect difference between annual and cumulative emissions
print(obj.df[["year", "emissions_total", "cumulative_emissions_total"]])
# %%
# Start from 1850 and add cumulative emissions to all rows

starting_value = obj.df.loc[0, "cumulative_emissions_total"] - obj.df.loc[0, "emissions_total"]

# Because we don't start at the first year, we need to add the starting value
obj.df["cumulative_emissions_total"] = starting_value + obj.df["emissions_total"].cumsum()

print(obj.df[["year", "emissions_total", "cumulative_emissions_total"]])

# %%
# <><><><><> Third part: Predict temperature anomaly <><><><><>

feature_columns = ["cumulative_emissions_total"]
target_columns = ["near_surface_temperature_anomaly"]

df_temp = obj.df.copy()
df_temp = df_temp.dropna(subset=feature_columns + target_columns)

X_train, X_test, y_train, y_test = train_test_split(
    df_temp[feature_columns], df_temp["near_surface_temperature_anomaly"],
    test_size=0.2, random_state=42
)

# Try with different polynomial degrees (2-6)
for degree in range(2, 7):
    model_test = make_pipeline(
        StandardScaler(),
        PolynomialFeatures(degree),
        LinearRegression()
    )
    model_test.fit(X_train, y_train)

    print(f"\nPolynomial degree {degree}:")
    print("R-squared:", r2_score(y_test, model_test.predict(X_test)))
    print("MAE:", mean_absolute_error(y_test, model_test.predict(X_test)))
    print("MSE:", mean_squared_error(y_test, model_test.predict(X_test)))
    print("RMSE:", np.sqrt(mean_squared_error(y_test, model_test.predict(X_test))))

# Try with linear regression
model_test = make_pipeline(
    StandardScaler(),
    LinearRegression()
)
model_test.fit(X_train, y_train)

print("\nLinear regression:")
print("R-squared:", r2_score(y_test, model_test.predict(X_test)))
print("MAE:", mean_absolute_error(y_test, model_test.predict(X_test)))
print("MSE:", mean_squared_error(y_test, model_test.predict(X_test)))
print("RMSE:", np.sqrt(mean_squared_error(y_test, model_test.predict(X_test))))

# %%
# Train with all data
# Temperature is expected to follow CO2 emissions, linear regression should be the best fit
model_temperature = make_pipeline(
    StandardScaler(),
    LinearRegression()
)
model_temperature.fit(df_temp[feature_columns], df_temp["near_surface_temperature_anomaly"])

# %%
# Compare actual and predicted temperature anomaly

plot_df = df_temp.sort_values("year")
predictions = model_temperature.predict(plot_df[feature_columns])
# We use interactive plot to better review the predictions
fig = px.scatter(df_temp, x="year", y="near_surface_temperature_anomaly",
    title="Temperature anomaly: Actual vs Predictions",
    labels={"near_surface_temperature_anomaly": "Temperature anomaly", "year": "Year"})
fig.add_scatter(
    x=plot_df["year"], y=predictions,
    mode="lines", name="Linear regression")
fig.show()

# %%
# Separate predicted from non-predicted temperature values
obj.df["is_predicted_temperature"] = obj.df["near_surface_temperature_anomaly"].isna()

# %%
# Use model to add predictions to our primary dataframe

obj.df["near_surface_temperature_anomaly_predicted"] = model_temperature.predict(obj.df[feature_columns])

# Print all rows
pd.set_option("display.max_rows", None)
print(obj.df[["year", "near_surface_temperature_anomaly", "near_surface_temperature_anomaly_predicted"]])

# %%
# Add column to separate predicted and actual temperature anomaly
obj.df["near_surface_temperature_anomaly_actual_and_predicted"] = obj.df["near_surface_temperature_anomaly"].copy().fillna(obj.df["near_surface_temperature_anomaly_predicted"])

# %%
# Visualize all temperature anomaly data in the dataframe

px.scatter(obj.df, x="year", y="near_surface_temperature_anomaly_actual_and_predicted",
    title="Temperature anomaly: Actual and future predictions",
    color="is_predicted_temperature",
    labels={"near_surface_temperature_anomaly": "Temperature anomaly", "year": "Year"}
).show()

# %%
# Save dataframe to csv
obj.df.to_csv(OUTPUTS_DIR / "climate_data_with_predictions.csv", index=False)

# %%
