# ccl2pp 
This repo is a simple program that converts MSCCL XML schedules into MSCCL++ Python DSL.

Only all-reduce, all-gather, and all-to-all collectives, and MemoryChannel are supported for now. All-gather only supported in the convert_get mode.

To use: ccl2pp <xml_schedule> <output_dsl>

# mscclpp

This converts DSL files into JSONs. Modifications to compile without GPUs.

###### Installation

Requires high number Python. 3.12 known to work.
```
cd mscclpp
source install.sh
```

###### Usage
```
cd mscclpp
source setup.sh
python gen_json.py <input_dsl>
```