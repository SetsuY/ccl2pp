use std::error::Error;
use std::fmt::{self, Debug, Display};
use std::fs;

use clap::Parser;
use serde::{Deserialize, Serialize};
use quick_xml::de;

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Algo {
	#[serde(rename = "@name")]
	name: String,
	#[serde(rename = "@proto")]
	proto: String,
	#[serde(rename = "@nchannels")]
	nchannels: usize,
	#[serde(rename = "@nchunksperloop")]
	nchunksperloop: usize,
	#[serde(rename = "@ngpus")]
	ngpus: usize,
	#[serde(rename = "@coll")]
	coll: String,
	#[serde(rename = "@inplace")]
	inplace: u32,
	// #[serde(rename = "@outofplace")]
	// outofplace: u32,
	#[serde(rename = "@minBytes")]
	min_bytes: u32,
	#[serde(rename = "@maxBytes")]
	max_bytes: u32,
	#[serde(default, rename = "gpu")]
	gpus: Vec<Gpu>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Gpu {
	#[serde(rename = "@id")]
	id: usize,
	#[serde(rename = "@i_chunks")]
	i_chunks: usize,
	#[serde(rename = "@o_chunks")]
	o_chunks: usize,
	#[serde(rename = "@s_chunks")]
	s_chunks: usize,
	#[serde(default, rename = "tb")]
	ports: Vec<Port>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Port {
	#[serde(rename = "@id")]
	id: usize,
	#[serde(rename = "@send")]
	send: isize,
	#[serde(rename = "@recv")]
	recv: isize,
	#[serde(rename = "@chan")]
	chan: usize,
	#[serde(default, rename = "step")]
	steps: Vec<Step>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
struct Step {
	#[serde(rename = "@s")]
	s: usize,
	#[serde(rename = "@type")]
	transact_type: String,
	#[serde(rename = "@srcbuf")]
	srcbuf: String,
	#[serde(rename = "@srcoff")]
	srcoff: usize,
	#[serde(rename = "@dstbuf")]
	dstbuf: String,
	#[serde(rename = "@dstoff")]
	dstoff: usize,
	#[serde(rename = "@cnt")]
	cnt: usize,
	#[serde(rename = "@depid")]
	depid: isize,
	#[serde(rename = "@deps")]
	deps: isize,
	#[serde(rename = "@hasdep")]
	hasdep: u32,
}

fn get_rank_name(gpuid: usize) -> String {
	format!("rank{}", gpuid)
}

fn get_buf_name(gpuid: usize) -> String {
	format!("buf{}", gpuid)
}

fn get_chan_name(from: usize, to: usize) -> String {
	format!("chan{}_{}", from, to)
}

fn ranks_buf_preamble(algo: &Algo) -> String {
	let mut preamble: String = String::new();
	for gpu in algo.gpus.iter() {
		preamble.push_str(&format!(
			"\t\t{} = rank.Rank({})\n",
			get_rank_name(gpu.id),
			gpu.id,
		));
		preamble.push_str(&format!(
			"\t\t{} = {}.get_output_buffer()\n",
			get_buf_name(gpu.id),
			get_rank_name(gpu.id),
		));
	}
	for gpu in algo.gpus.iter() {
		for port in gpu.ports.iter() {
			if port.send == -1 { continue; }
			preamble.push_str(&format!(
				"\t\t{} = channel.MemoryChannel({}, {})\n",
				get_chan_name(gpu.id, port.send as usize),
				port.send,
				gpu.id,
			));
		}
	}
	preamble
}

fn convert_get(algo: &Algo) -> String {
	let mut dsl_get = ranks_buf_preamble(algo);
	for gpu in algo.gpus.iter() {
		dsl_get.push_str(&format!("\t\t# -----GPU {}-----\n", gpu.id));
		dsl_get.push_str(&schedule_per_gpu_get(gpu));
	}
	dsl_get.push_str("\t\treturn prog");
	dsl_get
}

fn schedule_per_gpu_get(sch: &Gpu) -> String {
	let mut step_ops: Vec<String> = Vec::new();
	let mut sync_str: String = String::new();
	for port in sch.ports.iter() {
		if port.recv == -1 { continue; }
		for step in port.steps.iter() {
			if step.transact_type != "r" { continue; }
			if step.s >= step_ops.len() {
				step_ops.resize_with(step.s + 1, String::new);
			}
			step_ops[step.s].push_str(&format!(
				"\t\t{}.{}({}[{}:{}], {}[{}:{}], tb={})\n",
				get_chan_name(port.recv as usize, sch.id),
				if step.transact_type == "r" { "reduce" } else { "get" },
				get_buf_name(sch.id),
				step.dstoff,
				step.dstoff + 1,
				get_buf_name(port.recv as usize),
				step.srcoff,
				step.srcoff + 1,
				port.id,
			));
		}
		sync_str.push_str(&format!(
			"\t\t{}.signal(tb={}, data_sync=internal.types.SyncType.before)\n",
			get_chan_name(port.recv as usize, sch.id),
			port.id,
		));
	}
	for port in sch.ports.iter() {
		if port.recv == -1 { continue; }
		sync_str.push_str(&format!(
			"\t\t{}.wait(tb={}, data_sync=internal.types.SyncType.after)\n",
			get_chan_name(port.recv as usize, sch.id),
			port.id,
		));
	}
	let mut dsl_str: String = String::new();
	for ops in step_ops {
		dsl_str.push_str(&ops);
		dsl_str.push_str(&sync_str);
	}
	dsl_str
}

fn convert_put(algo: &Algo) -> String {
	let mut dsl_put = ranks_buf_preamble(algo);
	for gpu in algo.gpus.iter() {
		dsl_put.push_str(&format!("\t\t# -----GPU {}-----\n", gpu.id));
		dsl_put.push_str(&schedule_per_gpu_put(gpu));
	}
	dsl_put.push_str("\t\treturn prog");
	dsl_put
}

fn schedule_per_gpu_put(sch: &Gpu) -> String {
	let mut step_ops: Vec<String> = Vec::new();
	let mut step_signals: Vec<String> = Vec::new();
	let mut step_waits: Vec<String> = Vec::new();
	for port in sch.ports.iter() {
		if port.send == -1 { continue; }
		for step in port.steps.iter() {
			if step.transact_type != "s" { continue; }
			if step.s >= step_ops.len() {
				step_ops.resize_with(step.s + 1, String::new);
				step_signals.resize_with(step.s + 1, String::new);
			}
			step_ops[step.s].push_str(&format!(
				"\t\t{}.put({}[{}:{}], {}[{}:{}], tb={})\n",
				get_chan_name(sch.id, port.send as usize),
				get_buf_name(port.send as usize),
				step.dstoff,
				step.dstoff + 1,
				get_buf_name(sch.id),
				step.srcoff,
				step.srcoff + 1,
				port.id,
			));
			step_signals[step.s].push_str(&format!(
				"\t\t{}.signal(tb={}, data_sync=internal.types.SyncType.before)\n",
				get_chan_name(sch.id, port.send as usize),
				port.id,
			));
		}
	}
	// Wait on the local reverse channel once per recv; pairs with the peer's put+signal.
	for port in sch.ports.iter() {
		if port.recv == -1 { continue; }
		for step in port.steps.iter() {
			if step.transact_type != "r" { continue; }
			if step.s >= step_waits.len() {
				step_waits.resize_with(step.s + 1, String::new);
			}
			step_waits[step.s].push_str(&format!(
				"\t\t{}.wait(tb={}, data_sync=internal.types.SyncType.after)\n",
				get_chan_name(sch.id, port.recv as usize),
				port.id,
			));
		}
	}
	let nsteps = step_ops.len().max(step_waits.len());
	step_ops.resize_with(nsteps, String::new);
	step_signals.resize_with(nsteps, String::new);
	step_waits.resize_with(nsteps, String::new);
	let mut dsl_str: String = String::new();
	for i in 0..nsteps {
		dsl_str.push_str(&step_ops[i]);
		dsl_str.push_str(&step_signals[i]);
		dsl_str.push_str(&step_waits[i]);
	}
	dsl_str
}

struct CollectiveNameError;

impl Debug for CollectiveNameError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Unknwon Collective Name!")
	}
}

impl Display for CollectiveNameError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "Unknwon Collective Name!")
	}
}

impl Error for CollectiveNameError {}

fn decide_collective(orig_desc: &str) -> Result<&str, Box<dyn Error>> {
	if orig_desc == "allreduce" {
		Ok("AllReduce") 
	} else if orig_desc == "allgather" {
		Ok("AllGather")
	} else if orig_desc == "alltoall" {
		Ok("AllToAll")
	} else {
		Err(Box::new(CollectiveNameError))
	}
}

#[derive(clap::ValueEnum, Copy, Clone, Debug)]
enum OpsDir {
	Put,
	Get,
}

#[derive(Parser)]
#[command(name = "ccl2pp")]
#[command(
	about = "Translate MSCCL XML to MSCCL++ DSL.",
	long_about = None,
)]
struct CliArgs {
	/// Input XML file
	xml: String,
	/// Output DSL file
	dsl: String,
	/// Operations direction (Put or Get). Forced Get when coll == allreduce.
	#[arg(long, value_enum, default_value_t=OpsDir::Put)]
	dir: OpsDir,
}

fn main() -> Result<(), Box<dyn Error>> {
	let args = CliArgs::parse();
	let schedule_file = fs::read_to_string(&args.xml)?;
	let schedule: Algo = de::from_str(&schedule_file)?;
	let mut out_dsl: String = String::new();

	out_dsl.push_str("from mscclpp.language import *\n");
	out_dsl.push_str("def comm_program(spec):\n");
	out_dsl.push_str(&format!("\tnum_gpus = {}\n\tchunk_factor = {}\n", schedule.ngpus, schedule.nchunksperloop / schedule.ngpus));
	out_dsl.push_str(&format!(
			"\tcollective = collectives.{}(num_gpus, chunk_factor, inplace={})\n",
			decide_collective(&schedule.coll)?,
			if schedule.inplace == 1 { "True" } else { "False" },
		));
	out_dsl.push_str("\twith program.CollectiveProgram(");
	out_dsl.push_str(&format!("\"{}\",", schedule.name));
	out_dsl.push_str(&format!(
			"collective,num_gpus,protocol=\"{}\",min_message_size={},max_message_size={}) as prog:\n",
			schedule.proto,
			schedule.min_bytes,
			schedule.max_bytes,
		));
	if schedule.coll == "allreduce" {
		out_dsl.push_str(&convert_get(&schedule));
	} else {
		match args.dir {
			OpsDir::Put => { out_dsl.push_str(&convert_put(&schedule)); }
			OpsDir::Get => { out_dsl.push_str(&convert_get(&schedule)); }
		}
	}
	fs::write(&args.dsl, &out_dsl)?;
	Ok(())
}
