# data-science-and-machine-learning-SWBIO
Here for the exam, will be taken down once marks have been received

# Random Forest Model for MD Analysis

This is a simple Random Forest model designed to analyse molecular dynamics simulation data, with averaged time blocks as rows and structural features as columns. Model also includes leave one out metrics

Useful for identifying subtle structural differences between wild-type and mutant proteins.

## Requirements
Requires Python and the following packages:

scikit-learn
SHAP
NumPy
pandas

## Usage
Place the script and input CSV files in the same directory.

Execute using: python3 rf_model.py

## Outputs
The script creates an output folder containing results that can be analysed and plotted.

These include model performance metrics and feature importance information to help identify which structural properties distinguish WT and mutant proteins

## Note
High classification performance indicates the model can distinguish between structural states, but DOES NOT necessarily demonstrate a biologically significant effect.

The data in this directory is dummy data
