# ccl2pp 
This repo is a simple program that converts MSCCL XML schedules into MSCCL++ Python DSL.

Only all-reduce, all-gather, and all-to-all collectives, and MemoryChannel are supported for now. All-gather only supported in the convert_get mode.
Right now you have to modify the source to switch between get and put. CLI is TODO.

To use: ccl2pp <xml_schedule> <output_dsl>
