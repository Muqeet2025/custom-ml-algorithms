# Custom Decision Tree & Random Forest

A machine learning project implementing a **Decision Tree Classifier** and **Random Forest Classifier from scratch** using Python and NumPy.

The project focuses on understanding the core mathematics and algorithms behind tree-based machine learning models without using Scikit-Learn's modeling classes.

## Features

- Gini Impurity and Information Gain
- Recursive Decision Tree implementation
- Node-based tree structure
- Configurable maximum tree depth
- Bootstrap sampling for Random Forest
- Random feature selection
- Multiple decision trees combined into a Random Forest
- Model prediction
- PyTest test suite
- Accuracy, Precision, and Training Time benchmarking
- Comparison with Scikit-Learn

## Project Structure

```text
custom-ml-algorithms/
│
├── examples/
│   ├── benchmark.py
│   └── gini.py
│
├── src/
│   └── custom_ml_algorithms/
│       ├── __init__.py
│       ├── decision_tree.py
│       ├── metrics.py
│       └── random_forest.py
│
├── tests/
│   ├── test_decision_tree.py
│   ├── test_metrics.py
│   └── test_random_forest.py
│
├── .gitignore
├── pyproject.toml
├── pytest.ini
├── requirements.txt
└── README.md
```

Install the project in editable mode for normal package usage:

```bash
python -m pip install -e ".[dev,examples]"
```

The test configuration also includes `src` on the Python path, so tests can
run directly from a checkout after installing pytest:

```

The examples can also be run directly from the repository:

```bash
python examples/gini.py
python examples/benchmark.py
```bash
python -m pytest