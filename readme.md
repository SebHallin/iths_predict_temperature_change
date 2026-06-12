# Predict temperature change based on CO2 emissions

## Problem
We want to figure out if it's possible to estimate temperature change using regression models, based on historical temperature anomalies and CO2 emissions. To be able to accomplish this, we need to estimate annual CO2 emissions and calculate cumulative CO2 emissions first, then use the cumulative CO2 emissions to estimate future temperature change.

## Dataset

Different greenhouse gases have different lifetimes in the atmosphere, to simplify the problem we use only CO2.

The datasets are loaded automatically from [Our World In Data](https://ourworldindata.org).

We import both annual and cumulative CO2 emissions. The CO2-data does not include land use changes, which can be a significant factor in the total emissions.

The temperature anomaly data is loaded from the same source.

## Preprocessing data

We load data from three different URLs and merge them into one dataframe.

The data is cleaned by removing missing values, these should be predicted rather than being ignored.

The only common entity between the three datasets is "World", so we exclude all other entities.

The temperature anomaly data begins in 1850, so we filter the other datasets to only include data from 1850 onwards.

Our features and target variables are:
- year -> emissions_total
- cumulative_emissions_total -> near_surface_temperature_anomaly

## Model

The solution is divided into three parts:
1. Estimate annual CO2 emissions
2. Calculate cumulative CO2 emissions
3. Estimate future temperature change

We use train_test_split with 80/20 split to validate the model. This is a common practice to avoid overfitting and to get a better estimate of the model's performance.

When comparing model results in this project, the different types of metrics (R-squared, MAE, MSE) shows similar results, therefore only R-squared is documented below.

### Estimate annual CO2 emissions
We compared polynomial and ridge regression models to find out which model is the best fit. Polynomial degree 5 is slightly better than Ridge.
Polynomial degree 6 did have the best result, but could be caused by overfitting, that's why we chose degree 5.

Ridge (alpha=0.5, solver='auto'), R-squared: 0.9932
Polynomial degree 5, R-squared: 0.9936
Polynomial degree 6, R-squared: 0.9945

### Calculate cumulative CO2 emissions
This step is straightforward, we just add the annual emissions to the cumulative emissions. The calculation was validated/compared with actual cumulative emissions to make sure there's no hidden logic in the data.

### Estimate future temperature change
We compared polynomial and linear regression models to find out which model is the best fit. It was similar results/metrics, but the polynomial degree 3 and 4 are slightly better.
The expected result is that temperature anomaly follows cumulative CO2 emissions, so linear regression should be the best fit for logical/scientific reasons. We discard the unexpected result as random/overfitting.

Linear regression, R-squared: 0.9133
Polynomial degree 3, R-squared: 0.9172
Polynomial degree 4, R-squared: 0.9158

### Results
The results are similar to what's expected based on scientific predictions. Selected models were chosen based on these predictions rather than the metrics in some cases, as described above.

## Ethics

The current model is based on the current data and trends, not estimated political decisions. The model should rather be used as a "what-if" to understand the potential consequences of our current behavior.

The model might predict what's expected, rather than a result of the data. These kind of predictions must be validated by scientists and experts.

If used wrongly, it risks giving a misleading picture, which in turn can have enormous consequences for many generations to come. Many parts are missing in the data and tipping points can risk accelerating the temperature.

This model is far from perfect, emissions can never be predicted with 100% accuracy. The result should never be used to slow down the effort to reduce emissions, it's intended to be used to motivate and inspire people to take action.

## Future development

The current model has no adjustment for climate tipping points, those might affect energy consumption for example (increasing transportation, heating, cooling, etc.).

With more data, for example with land use changes and other greenhouse gases, it's possible to improve the accuracy of the model.

With some adjustments, it's possible to give the model a few different scenarios to see how different political decisions would affect the emissions. It would also be possible to see what would happen if the entire world would have the same anomalies as a specific country.

## How to run the project

1. Clone the repository
2. Install the dependencies (requirements.txt)
3. Run the project in VSCode using jupyter extension (scripts/train.py)
