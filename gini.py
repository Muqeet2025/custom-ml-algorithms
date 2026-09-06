import numpy as np
import sys
from pathlib import Path
# Allow importing from the scr directory
sys.path.append(str(Path(__file__).resolve().parents[1]))
from src.metrics import gini_impurity
# Example 1: Completely pure node
y1 = np.array([0,0,0,0])
# Example 2: 50% class 0 and 50% class 1
y2 = np.array([0,0,1,1])
# Example 3: Mostly class 0
y3 = np.array([0,0,0,0,1])
print("Example 1:")
print("Gini:", gini_impurity(y1))
print("\nExample 2:")
print("Gini:", gini_impurity(y2) )
print("\nExample 3:")
print("Gini:", gini_impurity(y3))
      