# ccl2pp 
This repo is a simple program that converts MSCCL XML schedules into MSCCL++ Python DSL.

Only all-reduce, all-gather, and all-to-all collectives, and MemoryChannel are supported for now. All-gather only supported in the convert_get mode.

To use: ccl2pp <xml_schedule> <output_dsl>

# A2A Synthesis

#### Installation
```
source install.sh
```

#### Usage


Requires Gurobi (for now)

###### Regular

```
source setup.sh
python python_scripts/gen_coll_comm_a2a.py --topology example/topologies/kite_large.map --algorithm pMCF --xml example/xmls/kite_large_pMCF_1c.xml
```

So on Negishi
```
srun --account mithuna -p cpu --cpus-per-task=16 --pty bash -ic  "source setup.sh && python python_scripts/gen_coll_comm_a2a.py --topology example/topologies/kite_large.map --algorithm pMCF --xml example/xmls/kite_large_pMCF_1c.xml"
```

###### TPU (3D) symmetry

Complicated but required to scale to 8k nodes. Here's a small example
```
python python_scripts/gen_coll_comm_a2a_tpuv4_sym.py --topology example/topologies/pt_2c_128r_6p_4x4x8.map --algorithm pMCF --xml example/xmls/pt_2c_128r_6p_4x4x8_sym_4x4x4_trans.xml --symmetric --mc_dims 4 4 4 --xyzc_dims 4 4 8 4 --sym_type trans
```

# mscclpp

This converts DSL files into JSONs. Modifications to compile without GPUs.

#### Installation

Requires high number Python. 3.12 known to work.
```
cd mscclpp
source install.sh
```

#### Usage
```
cd mscclpp
source setup.sh
python gen_json.py <input_dsl> [-o <out_json>]
```