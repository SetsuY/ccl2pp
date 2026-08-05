#!/bin/bash

source venv_a2a_synth/bin/activate

echo "Python Gurobi version:"
python -c "import gurobipy; print(gurobipy.gurobi.version())"


echo "Setup complete"
echo "--------------"