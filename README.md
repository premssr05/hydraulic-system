# Diagnosing internal pump leakage with Bayesian networks

Can a minute of sensor data distinguish weak leakage from severe leakage? How much does measured flow differ when we compare equivalent rig settings?

## Run locally

Use Python 3.12. From the project root on macOS or Linux run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python hydraulic.py
python -m unittest -v
```

The first run downloads the UCI archive and checks its SHA-256. For offline analysis place the original archive in the project root as data.zip. The script writes results.json and cycles.csv with one held-out prediction per cycle. Class order is none, weak, severe. To fit the categorical network on all cycles and score twelve successive five-second FS1 means in L/min, try the first training example

```bash
python hydraulic.py --predict 0.2093 1.76628 8.13016 7.54306 7.8456 7.5321 7.79172 8.08484 7.86062 8.01338 7.87244 7.86828
```

## Read the notebooks in order

Open from the root in VS Code with the Jupyter extension and select the virtual environment. Each notebook runs independently.

1. [Explore the rig](01_rig.ipynb) aligns sensors and plots load windows.
2. [Diagnose leakage](02_diagnosis.ipynb) compares five classifiers and reconstructs a mistaken posterior by hand.
3. [Compare flow](03_flow_contrast.ipynb) checks overlap, standardizes by rig settings and examines sensitivity to instability.

## Results

Five-fold grouped predictions on 2,205 cycles from one rig. Each of 48 cooler, valve and accumulator settings appears in one validation fold.

| Model | Accuracy | Macro F1 | Log loss |
|---|---:|---:|---:|
| Class prior | 55.37% | .238 | 1.014 |
| Gaussian flow mean | 60.14% | .362 | 1.235 |
| Gaussian three means | 60.09% | .362 | 1.549 |
| Gaussian flow windows | 60.68% | .375 | 3.355 |
| Categorical flow windows | 93.06% | .901 | .439 |
| Random forest | 99.64% | .995 | .022 |

The categorical network correctly identified 371 of 492 weak leaks. Its conditional independence assumption can exaggerate confidence. The forest made eight errors. Reusing folds during model development makes these exploratory estimates. Test on independent hardware before considering operational use.

Across matched settings, FS1 averaged 0.947 L/min higher without leakage than with severe leakage. Unmeasured thermal history and run order could influence this association. It does not quantify the effect of a field repair.

## Data credit

Nikolai Helwig, Eliseo Pignanelli and Andreas Schütze, [Condition Monitoring of Hydraulic Systems](https://doi.org/10.24432/C5CW21), UCI Machine Learning Repository, CC BY 4.0. The notebooks aggregate measurements and derive new model outputs. See also the [original paper](https://doi.org/10.1109/I2MTC.2015.7151267).
