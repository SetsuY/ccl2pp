#!/bin/bash


# # Must have recent Python. 3.12 known to work
# # -------------------------------------------
# # this is how I do it on Negishi (previously made the py312 env)
# ml conda
# conda activate conda_venv_py312
# python --version

python -m venv venv_a2a_synth
source venv_a2a_synth/bin/activate

pip install --upgrade pip wheel six setuptools

pip install -r requirements.txt
