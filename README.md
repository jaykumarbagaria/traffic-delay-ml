# Machine Learning Prediction of Traffic Delay using SUMO

## Overview
This project demonstrates how traffic simulation data can be used to train machine learning models for predicting vehicle delay at intersections.

The workflow integrates traffic simulation using SUMO with machine learning models implemented in Python.

## Methodology

1. A signalized intersection network was generated using SUMO.
2. Traffic demand was created using the randomTrips tool.
3. Vehicle-level simulation output was collected from tripinfo.xml.
4. A dataset was constructed containing:
   - travel duration
   - waiting time
   - traffic delay
5. Machine learning models were trained to predict traffic delay.

## Dataset

The dataset contains approximately **2900 simulated vehicles** with the following features:

- duration – travel time of each vehicle
- waiting_time – time spent stopped
- delay – time lost due to traffic conditions

## Machine Learning Models

Two models were evaluated:

| Model | RMSE |
|------|------|
| Random Forest | ~1.83 seconds |
| Linear Regression | ~1.79 seconds |

Both models achieved similar predictive performance due to the relatively simple feature set.

## Feature Importance

The Random Forest model indicates that **travel duration** is the dominant predictor of vehicle delay in this low-congestion simulation scenario.

![Feature Importance](images/feature_importance.png)

## Delay Distribution

The distribution of simulated vehicle delay is shown below.

![Delay Distribution](images/delay_distribution.png)

## Technologies Used

- SUMO (Simulation of Urban Mobility)
- Python
- Pandas
- Scikit-learn
- Matplotlib

## Project Structure

simulation/ SUMO network and configuration
data/ generated traffic datasets
notebooks/ data processing and ML training scripts
images/ generated plots


## Conclusion

This project demonstrates a reproducible pipeline combining transportation simulation and machine learning for traffic delay prediction.
