# Copy this file to the project directory containing .venv, data and runtime.
from __future__ import annotations

import os

# Keep this script in the same simple style as the original GSM8K benchmark:
# edit constants below, then run the file directly.
os.environ.setdefault("ASCEND_RT_VISIBLE_DEVICES", "4,5,6,7")
# The MoE dispatch kernel needs more than the HCCL default on this checkpoint.
os.environ.setdefault("HCCL_BUFFSIZE", "1280")
os.environ.setdefault("HCCL_OP_EXPANSION_MODE", "AIV")
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
# os.environ["VLLM_ASCEND_AV_SCORE_TOLERANCE"] = "0.01"
# os.environ["VLLM_VERSION"] = "0.17.0"

import hashlib
import json
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

def _use_project_python():
    script = Path(__file__).resolve()
    venv = script.parent / ".venv"
    python = venv / "bin" / "python"
    if not python.is_file():
        raise SystemExit(f"Project Python not found: {python}")

    library_path = [
        "/usr/local/Ascend/driver/lib64/driver",
        "/usr/local/Ascend/driver/lib64/common",
        "/usr/local/dcmi",
    ]
    library_path.extend(
        path for path in os.environ.get("LD_LIBRARY_PATH", "").split(":")
        if path and path not in library_path
    )
    libraries = ":".join(library_path)
    if Path(sys.prefix).resolve() != venv or os.environ.get("LD_LIBRARY_PATH") != libraries:
        env = {**os.environ, "LD_LIBRARY_PATH": libraries}
        os.execve(python, [str(python), "-u", str(script), *sys.argv[1:]], env)


if __name__ == "__main__":
    _use_project_python()

from transformers import AutoTokenizer
from vllm import EngineArgs, LLM, SamplingParams
from vllm.v1.metrics.reader import Counter, Vector



# False uses vLLM native adaptive verification. True uses DeepInfer.
ENABLE_DEEPINFER = False
# 0.0 selects the strict maximum. 0.03 allows a 3% throughput tolerance.
DEEPINFER_BUDGET_THROUGHPUT_TOLERANCE = 0.0
# Opt in to graph-local online cost correction for DeepInfer only.
DEEPINFER_LOCAL_GRAPH_COSTS = False
# Optional adjacent-graph delta correction. Keep local interpolation off.
DEEPINFER_GRAPH_DELTA_COSTS = False
# None preserves unscaled scores. Supply a scalar or one value per DSpark step.
DEEPINFER_CONFIDENCE_TEMPERATURE = None
# "auto" follows the settings below. "mixed" or "separate" forces one scheduler.
# "adaptive" selects split 7/10 or native mixed from live prefill demand.
# It works with either speculative backend; use synchronous FCFS and TP only.
SCHEDULE_MODE = "auto"
# None follows ENABLE_DEEPINFER. Set True or False for a controlled comparison.
SAMPLING_ACLGRAPH = None
# Capture one probability sampling graph for several nearby batch shapes.
DEEPINFER_BUCKETED_SAMPLING_ACLGRAPH = False
# The following switch applies only in auto mode.
DEEPINFER_SEPARATE_PREFILL_DECODE = True
# Split mode only. None uses the default periods (70, 100) in decode steps.
DEEPINFER_PREFILL_INTERVALS = (7, 10)
# Opt in to online mixed-step pricing. Auto mode then selects mixed scheduling.
DEEPINFER_MIXED_ONLINE_COSTS = False
# Learn the additional cost of increasing the verification budget.
DEEPINFER_MIXED_MARGINAL_COSTS = False
TEMPERATURE = 0
TOP_P = 1.0
TOP_K = 1
DEEPINFER_DRAFT_THRESHOLD = True
# Optional sparse proposal storage for bounded positive-temperature DSpark drafts.
DEEPINFER_COMPACT_DRAFT_CACHE = False
max_num_seqs = 128
num_prompts= 128

def json_safe(x: Any):
    """Best-effort conversion to JSON-serializable types."""
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, dict):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if hasattr(x, "__dict__"):
        return json_safe(vars(x))
    return str(x)


def split_list(lst, n: int):
    """Split a list into n roughly equal chunks."""
    chunk_size = math.ceil(len(lst) / n)
    return [lst[i : i + chunk_size] for i in range(0, len(lst), chunk_size)]


def get_chunk(lst, n: int, k: int):
    chunks = split_list(lst, n)
    return chunks[k]


def read_jsonl(path: str):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def maybe_download_gsm8k(data_path: str) -> str:
    """
    Downloads GSM8K test.jsonl from OpenAI's grade-school-math repo if missing.
    Uses curl/wget if available, same idea as the original GSM8K script.
    """
    if os.path.isfile(data_path):
        return data_path

    url = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(data_path)) or ".", exist_ok=True)

    cmd = None
    if os.system("command -v curl >/dev/null 2>&1") == 0:
        cmd = f'curl -L "{url}" -o "{data_path}"'
    elif os.system("command -v wget >/dev/null 2>&1") == 0:
        cmd = f'wget -O "{data_path}" "{url}"'

    if cmd is None:
        raise RuntimeError(
            f"{data_path} not found, and neither curl nor wget is available to download GSM8K."
        )

    rc = os.system(cmd)
    if rc != 0 or not os.path.isfile(data_path):
        raise RuntimeError(f"Failed to download GSM8K to {data_path} (cmd: {cmd}).")
    return data_path


def load_swe_records(path: str, strict_json: bool = False) -> list[dict[str, Any]]:
    """
    Load SWE-style data from either:
      1. JSONL: one object per line, each with {'messages': [...]}.
      2. JSON: a list of objects.
      3. JSON: a single object with {'messages': [...]}.

    If strict_json=False, bad JSONL lines are skipped with a warning. This is useful
    for quick speed benchmarks where the dataset file may contain a few broken rows.
    """
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return []

    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            # Support either {"messages": ...} or {"data": [{...}, ...]}.
            if isinstance(obj.get("data"), list):
                return [x for x in obj["data"] if isinstance(x, dict)]
            return [obj]
        raise ValueError(f"Unsupported top-level JSON type: {type(obj)}")
    except json.JSONDecodeError:
        records = []
        for line_no, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    records.append(obj)
            except json.JSONDecodeError as e:
                msg = f"Bad JSONL line {line_no} in {path}: {e}"
                if strict_json:
                    raise RuntimeError(msg) from e
                print("WARNING:", msg, "-- skipped")
        return records


def apply_chat_template(
    tokenizer,
    messages: list[dict[str, str]],
    enable_thinking: bool = False,
) -> str:
    """DeepSeek-V4 prompt encoder for basic system/user/assistant chat."""

    BOS = "<｜begin▁of▁sentence｜>"
    EOS = "<｜end▁of▁sentence｜>"
    USER = "<｜User｜>"
    ASSISTANT = "<｜Assistant｜>"

    prompt = BOS

    for msg in messages:
        role = msg["role"]
        content = msg.get("content", "")

        if role == "system":
            prompt += content

        elif role == "user":
            prompt += USER + content

        elif role == "assistant":
            prompt += ASSISTANT

            prompt += "</think>"
            prompt += content
            prompt += EOS

        else:
            raise ValueError(f"Unsupported DSV4 role: {role!r}")

    prompt += ASSISTANT

    if enable_thinking:
        prompt += "<think>"
    else:
        prompt += "</think>"

    return prompt

def extract_swe_messages(record: dict[str, Any], prompt_mode: str) -> list[dict[str, str]]:
    """
    Convert a SWE record into chat messages.

    prompt_mode:
      - 'initial': keep system + first user/problem statement only. This is the
        default and avoids putting previous assistant/tool traces into the prompt.
      - 'all_user': keep system + all user messages.
      - 'full_chat': keep system/user/assistant messages, drop tool messages.
    """
    raw_messages = record.get("messages")

    if not isinstance(raw_messages, list):
        # Fallbacks for other dataset layouts.
        for key in ("prompt", "question", "problem", "issue", "text"):
            val = record.get(key)
            if isinstance(val, str) and val.strip():
                return [{"role": "user", "content": val.strip()}]
        return []

    messages: list[dict[str, str]] = []

    if prompt_mode == "initial":
        for msg in raw_messages:
            role = msg.get("role")
            content = msg.get("content")
            if role in ("assistant", "tool"):
                break
            if role in ("system", "user") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        return messages

    if prompt_mode == "all_user":
        for msg in raw_messages:
            role = msg.get("role")
            content = msg.get("content")
            if role in ("system", "user") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        return messages

    if prompt_mode == "full_chat":
        for msg in raw_messages:
            role = msg.get("role")
            content = msg.get("content")
            if role in ("system", "user", "assistant") and isinstance(content, str) and content.strip():
                messages.append({"role": role, "content": content})
        # If the last kept message is assistant, remove it so generation starts as assistant.
        while messages and messages[-1]["role"] == "assistant":
            messages.pop()
        return messages

    raise ValueError(f"Unknown SWE_PROMPT_MODE={prompt_mode!r}")


def build_gsm8k_inputs(gsm8k_path: str, tokenizer, num_gsm8k: int) -> list[dict[str, Any]]:
    gsm8k_path = maybe_download_gsm8k(gsm8k_path)
    rows = list(read_jsonl(gsm8k_path))
    rows = rows[:num_gsm8k]

    inputs = []
    for i, row in enumerate(rows):
        question = row["question"]
        user_content = question + "\nPlease reason step by step, and put your final answer within \\boxed{}."
        prompt = apply_chat_template(
            tokenizer,
            [{"role": "user", "content": user_content}],
            enable_thinking=False,
        )
        inputs.append(
            {
                "source": "gsm8k",
                "source_idx": i,
                "prompt": prompt,
                "raw": {"question": question},
            }
        )
    return inputs


def build_swe_inputs(
    swe_path: str,
    tokenizer,
    num_swe: int,
    prompt_mode: str,
    strict_json: bool,
) -> list[dict[str, Any]]:
    records = load_swe_records(swe_path, strict_json=strict_json)
    records = records[:num_swe]

    inputs = []
    for i, record in enumerate(records):
        messages = extract_swe_messages(record, prompt_mode=prompt_mode)
        if not messages:
            continue
        prompt = apply_chat_template(tokenizer, messages, enable_thinking=False)
        inputs.append(
            {
                "source": "swe",
                "source_idx": i,
                "prompt": prompt,
                "raw": {"messages": messages},
            }
        )
    return inputs


def interleave_inputs(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> list[dict[str, Any]]:
    mixed = []
    max_len = max(len(a), len(b))
    for i in range(max_len):
        if i < len(a):
            mixed.append(a[i])
        if i < len(b):
            mixed.append(b[i])
    return mixed


LOW_ACCEPTANCE_QUESTIONS = [
    "Compose a cycle of 24 tiny myths about extinct colors discovered inside broken mirrors. Each myth must name a saint, a machine, and a forbidden weather pattern.",
    "Write 60 telegrams sent by ambassadors from imaginary underwater republics during a lunar eclipse. Every telegram must imply a scandal without explaining it.",
    "Create a field notebook from a sleepwalking cartographer mapping cities that only exist during thunderstorms. Include invented street names, smells, currencies, and local superstitions.",
    "Write 40 museum labels for artifacts recovered from a civilization that worshipped punctuation marks. Each label should include material, ritual use, and a disputed translation.",
    "Produce a court transcript where migrating birds sue a clockmaker for stealing autumn. The witnesses must include animals, machines, and one unreliable comet.",
    "Write a long recipe book for meals served at diplomatic banquets between ghosts and robots. Each recipe must contain an impossible ingredient and a political consequence.",
    "Generate 75 fortune-cookie messages from a monastery of mathematicians who predict emotions instead of events. Make each fortune cryptic and slightly unsettling.",
    "Write a travel guide to 12 train stations located inside famous paintings. Describe customs, ticket rules, local dangers, and what travelers must never say.",
    "Compose 50 classified ads from a newspaper printed in a city where memories can be rented. Each ad must reveal a different social class and hidden conflict.",
    "Write a bestiary entry for 30 insects that live in libraries and feed on metaphors. Include anatomy, behavior, habitat, and how scholars misclassify them.",
    "Create 48 radio announcements from a colony on Mars that has accidentally elected a weather balloon as mayor. Vary the tone from cheerful to ominous.",
    "Write an epic poem summary in 36 stanzas about a chess tournament between volcanoes, glaciers, and abandoned satellites. Each stanza needs a new rule of the game.",
    "Generate 64 short diary entries from a perfume apprentice learning to bottle historical events as scents. Each entry must name a scent note and a moral dilemma.",
    "Write 80 captions for photographs taken at weddings between humans and abstract concepts like Silence, Debt, Gravity, and Nostalgia.",
    "Create a bureaucratic manual for registering dragons as public transportation. Include forms, edge cases, safety warnings, and examples of fraudulent dragons.",
    "Write a sequence of letters between two rival astronomers who discover constellations are rearranging themselves to spell insults.",
    "Produce 52 encyclopedia entries from an alternate Earth where musical instruments are legal persons. Each entry must mention laws, crimes, and family lineage.",
    "Write a noir detective story outline where the detective is a candle, the victim is a rumor, and the city is built inside a whale.",
    "Generate 100 two-line prophecies written by a broken vending machine in a desert airport. Every prophecy must include a snack, a date, and a betrayal.",
    "Write a ship log from a vessel sailing across an ocean of ink. Each entry should introduce new calligraphic storms, alphabet reefs, and diplomatic incidents.",
    "Compose 45 rejection letters from a university that admits only imaginary friends. Each letter must be polite, absurd, and specific.",
    "Write a taxonomy of 33 types of silence found in royal palaces. Include origin, social function, danger level, and known antidote.",
    "Create 70 overheard conversations at a market where people trade shadows, apologies, and spare childhoods. Each conversation must be exactly three sentences.",
    "Write a long ethnographic report about a mountain village where everyone changes profession when the moon changes shape.",
    "Generate 50 safety instructions for tourists visiting a clocktower where every floor belongs to a different century.",
    "Write 30 obituaries for fictional explorers who died discovering things that should not have been discovered, such as polite earthquakes or carnivorous lullabies.",
    "Compose a diplomatic treaty between a kingdom of cats and a federation of haunted elevators. Include clauses, loopholes, and ceremonial insults.",
    "Write 90 chapter titles for a lost Victorian novel about accountants who audit dreams. Every title must suggest a different mystery.",
    "Create a catalog of 40 magical medical devices sold by an unreliable apothecary. For each, give symptoms treated, side effects, and legal status.",
    "Write a sermon delivered by an artificial intelligence to a congregation of shipwrecked mermaids. Make it solemn, strange, and emotionally conflicted.",
    "Generate 56 postcards from tourists visiting planets named after emotions. Each postcard must mention local food, weather, etiquette, and a personal regret.",
    "Write a spy dossier on 25 sentient buildings suspected of espionage. Include aliases, architectural style, known associates, and intercepted messages.",
    "Compose 64 haiku-like observations by a botanist studying flowers that bloom only when people lie. Avoid repeating flower names or lies.",
    "Write a handbook for children learning to tame miniature black holes as pets. Include chores, mistakes, punishments, and bedtime rituals.",
    "Generate 42 emergency broadcasts from a city where all statues have started giving contradictory advice.",
    "Write 100 names and brief legends for islands that drift through the sky and rearrange their geography every dawn.",
    "Create a courtroom closing argument defending a librarian accused of smuggling verbs across the border of a noun-only empire.",
    "Write 72 menu items from a restaurant at the end of time. Each item must include taste, memory triggered, and existential risk.",
    "Generate 50 minutes from meetings of a secret society devoted to repairing broken fairy tales. Each minute must include a motion, objection, and absurd resolution.",
    "Write a technical manual for operating a lighthouse that guides lost dreams rather than ships. Include calibration steps and failure modes.",
    "Compose 38 love letters exchanged between a glacier and a wildfire. Each letter should include geography, sensory detail, and impossible compromise.",
    "Write a news report series from a country where elections are decided by synchronized swimming performed by philosophers.",
    "Generate 84 one-paragraph legends about saints of obsolete technologies: fax machines, floppy disks, pagers, cathode-ray televisions, and dial-up modems.",
    "Create a police blotter from a town where crimes are committed by weather events. Include suspects, witnesses, damages, and unresolved clues.",
    "Write an academic abstract for 30 fake papers about the sociology of haunted household appliances.",
    "Compose a survival guide for diplomats stranded at a conference where every spoken metaphor becomes physically real.",
    "Generate 66 inventory records from a lost-and-found office that collects missing futures instead of objects.",
    "Write a long ceremonial speech for crowning a monarch who is secretly a map of the kingdom.",
]


def build_low_acceptance_inputs(
    tokenizer,
    num_low: int,
    random_seed: int = 777,
) -> list[dict[str, Any]]:
    """
    Low-acceptance synthetic prompts.

    These are intentionally strange, long-form, constraint-heavy creative tasks.
    They should be harder for the drafter to predict than deterministic QA/math.
    """
    rng = random.Random(random_seed)
    prompts = LOW_ACCEPTANCE_QUESTIONS.copy()
    rng.shuffle(prompts)

    inputs = []
    for i in range(num_low):
        question = prompts[i % len(prompts)]
        # Add a small deterministic variation after the first cycle so repeated
        # prompts are not byte-identical if num_low > len(LOW_ACCEPTANCE_QUESTIONS).
        if i >= len(prompts):
            question = (
                question
                + f"\nAdditional constraint: include recurring symbol #{i // len(prompts)} "
                  "and avoid ending two consecutive paragraphs with the same noun."
            )

        prompt = question
        inputs.append(
            {
                "source": "low_creative",
                "source_idx": i,
                "prompt": prompt,
                "raw": {"question": question},
            }
        )
    return inputs

def block_cycle_inputs(
    groups: list[tuple[str, list[dict[str, Any]], int]],
    num_cycles: int,
) -> list[dict[str, Any]]:
    """
    Build order like:
      low[:low_bs] -> mid[:mid_bs] -> high[:high_bs] -> repeat

    Each group can have its own block size.
    """
    mixed: list[dict[str, Any]] = []
    offsets = {name: 0 for name, _, _ in groups}

    for cycle_idx in range(num_cycles):
        for global_block_idx, (name, data, block_size) in enumerate(groups):
            if not data:
                continue

            start = offsets[name]
            end = start + block_size

            # Wrap around if the dataset is shorter than required.
            block = []
            for j in range(start, end):
                item = dict(data[j % len(data)])
                item["mix_block_name"] = name
                item["mix_cycle_idx"] = cycle_idx
                item["mix_block_pos"] = j - start
                item["mix_global_block_idx"] = global_block_idx
                item["mix_block_size"] = block_size
                block.append(item)

            mixed.extend(block)
            offsets[name] = end

    return mixed


def iter_fixed_batches(items: list[dict[str, Any]], batch_size: int):
    for start in range(0, len(items), batch_size):
        yield start // batch_size, items[start : start + batch_size]


def print_spec_metrics(llm, num_speculative_tokens: int):
    metrics = llm.get_metrics()
    print("metrics------------------")

    num_drafts = 0
    num_draft_tokens = 0
    num_accepted_tokens = 0
    num_verified_tokens = None
    acceptance_counts = [0] * num_speculative_tokens

    for metric in metrics:
        if metric.name == "vllm:spec_decode_num_drafts":
            assert isinstance(metric, Counter)
            num_drafts += metric.value
        elif metric.name == "vllm:spec_decode_num_draft_tokens":
            assert isinstance(metric, Counter)
            num_draft_tokens += metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens":
            assert isinstance(metric, Counter)
            num_accepted_tokens += metric.value
        elif metric.name == "vllm:spec_decode_num_verified_tokens":
            assert isinstance(metric, Counter)
            num_verified_tokens = (num_verified_tokens or 0) + metric.value
        elif metric.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            assert isinstance(metric, Vector)
            if len(acceptance_counts) < len(metric.values):
                acceptance_counts.extend([0] * (len(metric.values) - len(acceptance_counts)))
            for pos in range(len(metric.values)):
                acceptance_counts[pos] += metric.values[pos]

    print("-" * 50)
    print(f"num_drafts: {num_drafts}")
    print(f"num_draft_tokens: {num_draft_tokens}")
    print(f"num_accepted_tokens: {num_accepted_tokens}")
    if num_verified_tokens is not None:
        print(f"num_verified_tokens: {num_verified_tokens}")
        if num_drafts:
            print(f"mean verification length: {num_verified_tokens / num_drafts:.2f}")
    acceptance_length = 1 + (num_accepted_tokens / num_drafts) if num_drafts > 0 else 1
    print(f"mean acceptance length: {acceptance_length:.2f}")
    print("-" * 50)

    for i, count in enumerate(acceptance_counts):
        acceptance_rate = count / num_drafts if num_drafts > 0 else 0
        print(f"acceptance at token {i}: {acceptance_rate:.2f}")


def main(
    *,
    enable_deepinfer: bool | None = None,
    schedule: str | None = None,
    sampling_aclgraph: bool | None = None,
):
    use_deepinfer = ENABLE_DEEPINFER if enable_deepinfer is None else enable_deepinfer
    schedule = SCHEDULE_MODE if schedule is None else schedule
    if schedule not in ("auto", "mixed", "separate", "adaptive"):
        raise ValueError("schedule must be auto, mixed, separate or adaptive")
    default_separate = use_deepinfer and DEEPINFER_SEPARATE_PREFILL_DECODE
    separate_prefill_decode = default_separate if schedule == "auto" else schedule == "separate"
    mixed_marginal = use_deepinfer and DEEPINFER_MIXED_MARGINAL_COSTS
    mixed_online = use_deepinfer and (DEEPINFER_MIXED_ONLINE_COSTS or mixed_marginal)
    if mixed_online:
        if schedule in ("separate", "adaptive"):
            raise ValueError("Mixed online costs require --schedule mixed or auto.")
        separate_prefill_decode = False
    if sampling_aclgraph is None:
        sampling_aclgraph = SAMPLING_ACLGRAPH
    if sampling_aclgraph is None:
        sampling_aclgraph = use_deepinfer
    # -------------------------------------------------------------------------
    # Data config
    # -------------------------------------------------------------------------
    project_dir = Path(__file__).resolve().parent
    gsm8k_path = str(project_dir / "data" / "gsm8k-test.jsonl")
    swe_path = str(project_dir / "data" / "SWE_Next_SFT_Trajectories.jsonl")

    num_gsm8k = 320
    num_swe = 320
    num_chunks = 1
    chunk_idx = 0

    swe_prompt_mode = "full_chat"  # 'initial', 'all_user', or 'full_chat'
    strict_swe_json = False

    # Mix policy.
    #   64 low -> 32 mid -> 16 high -> repeat.
    block_size = 128   #128
    low_block_size = num_prompts
    mid_block_size = num_prompts
    high_block_size = num_prompts
    num_block_cycles = 2
    random_seed = 777
    run_block_by_block = False

    num_low = low_block_size * num_block_cycles
    num_mid = mid_block_size * num_block_cycles
    num_high = high_block_size * num_block_cycles

    answers_name = (
        "mixed_low_mid_high_speed_outputs_deepinfer.jsonl"
        if use_deepinfer else "mixed_low_mid_high_speed_outputs.jsonl"
    )
    if use_deepinfer and DEEPINFER_CONFIDENCE_TEMPERATURE is not None:
        answers_name = answers_name.removesuffix(".jsonl") + "_sts.jsonl"
    if use_deepinfer and DEEPINFER_LOCAL_GRAPH_COSTS:
        answers_name = answers_name.removesuffix(".jsonl") + "_local_costs.jsonl"
    if use_deepinfer and DEEPINFER_GRAPH_DELTA_COSTS:
        answers_name = answers_name.removesuffix(".jsonl") + "_delta.jsonl"
    if mixed_online:
        label = "marginal" if mixed_marginal else "online"
        answers_name = answers_name.removesuffix(".jsonl") + f"_{label}.jsonl"
    if schedule == "adaptive":
        answers_name = answers_name.removesuffix(".jsonl") + "_adaptive.jsonl"
    elif separate_prefill_decode != default_separate:
        label = "separate" if separate_prefill_decode else "mixed"
        answers_name = answers_name.removesuffix(".jsonl") + f"_{label}.jsonl"
    if sampling_aclgraph != use_deepinfer:
        label = "aclgraph" if sampling_aclgraph else "eager_sampling"
        answers_name = answers_name.removesuffix(".jsonl") + f"_{label}.jsonl"
    if TEMPERATURE != 0:
        temperature_label = str(TEMPERATURE).removesuffix(".0")
        answers_name = answers_name.removesuffix(".jsonl") + f"_temp{temperature_label}.jsonl"
    if (TOP_K, TOP_P) != (1, 1.0):
        answers_name = answers_name.removesuffix(".jsonl") + f"_topk{TOP_K}_topp{TOP_P:g}.jsonl"
    answers_file = str(project_dir / "results" / answers_name)
    model_name = str(project_dir / "runtime" / "models" / "DeepSeek-V4-Flash-DSpark-w4a8-test")
    draft_name = model_name


    disable_spec_decode = False
    num_speculative_tokens = 7

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    # In this default mapping:
    #   high = GSM8K       (usually deterministic / high acceptance)
    #   mid  = SWE         (usually code/chat / medium acceptance)
    #   low  = synthetic   (weird long-form creative / low acceptance)
    high_inputs = build_gsm8k_inputs(gsm8k_path, tokenizer, num_high)
    mid_inputs = build_swe_inputs(
        swe_path,
        tokenizer,
        num_swe=num_mid,
        prompt_mode=swe_prompt_mode,
        strict_json=strict_swe_json,
    )
    low_inputs = build_low_acceptance_inputs(
        tokenizer,
        num_low=num_low,
        random_seed=random_seed,
    )

    items = block_cycle_inputs(
        groups=[
            ("low", low_inputs, low_block_size),
            ("mid", mid_inputs, mid_block_size),
            ("high", high_inputs, high_block_size),
        ],
        num_cycles=num_block_cycles,
    )

    items = get_chunk(items, num_chunks, chunk_idx)

    if not items:
        raise RuntimeError("No inputs were loaded. Check gsm8k_path/swe_path and num_swe/num_gsm8k.")

    inputs = [x["prompt"] for x in items]
    # random.shuffle(inputs)

    print("Loaded inputs:")
    print(f"  Low synthetic: {len(low_inputs)}")
    print(f"  Mid SWE:       {len(mid_inputs)}")
    print(f"  High GSM8K:    {len(high_inputs)}")
    print(f"  Mixed/chunked total: {len(inputs)}")
    print(f"  Block size: {block_size}")
    print(f"  Block cycles: {num_block_cycles}")
    print(f"  Run block-by-block: {run_block_by_block}")
    print(f"  SWE prompt mode: {swe_prompt_mode}")
    print("First 12 block labels:", [x["mix_block_name"] for x in items[:12]])
    print("First input source:", items[0]["source"], "mix block:", items[0]["mix_block_name"])
    print("First prompt preview:")
    print(inputs[0][:1000])
    print("-" * 50)

    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        max_tokens=512,
        top_p=TOP_P,
        top_k=TOP_K,
    )

    # This offline run shares one SamplingParams across all requests.
    # Zero temperature and top-k=1 both give a point-mass draft. The
    # verifier already supports it without a dense proposal log-q cache.
    deepinfer_probabilistic = (
        use_deepinfer and sampling_params.temperature > 0 and sampling_params.top_k != 1
    )

    draft_top_k_cap = None
    if (DEEPINFER_DRAFT_THRESHOLD and deepinfer_probabilistic
            and 2 <= sampling_params.top_k <= 64):
        draft_top_k_cap = sampling_params.top_k

    speculative_config={
        "method": "dspark",
        "model": draft_name,
        "num_speculative_tokens": num_speculative_tokens,
        "draft_sample_method": "probabilistic" if deepinfer_probabilistic else "greedy",
        "deepinfer_use_framework_sampling": use_deepinfer and not deepinfer_probabilistic,
        "enable_adaptive_verification": True,
        "deepinfer_adaptive_verification": use_deepinfer,
        "deepinfer_separate_prefill_decode": separate_prefill_decode,
        "deepinfer_budget_throughput_tolerance": (
            DEEPINFER_BUDGET_THROUGHPUT_TOLERANCE if use_deepinfer else 0.0
        ),
    }

    if separate_prefill_decode and DEEPINFER_PREFILL_INTERVALS is not None:
        speculative_config["deepinfer_prefill_intervals"] = DEEPINFER_PREFILL_INTERVALS
    if use_deepinfer and DEEPINFER_LOCAL_GRAPH_COSTS:
        speculative_config["deepinfer_local_graph_costs"] = True
    if use_deepinfer and DEEPINFER_GRAPH_DELTA_COSTS:
        speculative_config["deepinfer_graph_delta_costs"] = True
    if mixed_online:
        speculative_config["deepinfer_mixed_online_costs"] = True
    if mixed_marginal:
        speculative_config["deepinfer_mixed_marginal_costs"] = True

    if use_deepinfer and DEEPINFER_CONFIDENCE_TEMPERATURE is not None:
        speculative_config["deepinfer_confidence_temperature"] = (
            DEEPINFER_CONFIDENCE_TEMPERATURE
        )

    engine_kwargs = dict(
        model=model_name,
        tensor_parallel_size=4,
        max_model_len=2048,
        max_num_batched_tokens=2048,
        max_num_seqs=max_num_seqs,
        block_size=128,
        gpu_memory_utilization=0.95 if sampling_params.temperature == 0 else 0.80,
        enable_prefix_caching=False,
        enable_expert_parallel=True,
        trust_remote_code=True,
        speculative_config=speculative_config,
        quantization="ascend",
        enforce_eager=False,
        disable_log_stats = False,
        async_scheduling=False,
        compilation_config={
            "cudagraph_capture_sizes":  sorted(list(set([x for i in [121, 122, 123, 124, 125, 126, 127, 128] for x in [3*i,4*i,5*i,6*i,7*i,8*i]]))),
            "cudagraph_mode": "FULL", #FULL_DECODE_ONLY PIECEWISE
        },
        additional_config={
            "ascend_compilation_config": {
                "enable_dspark_sampling_aclgraph": sampling_aclgraph,
                "enable_dspark_bucketed_sampling_aclgraph": (
                    sampling_aclgraph and DEEPINFER_BUCKETED_SAMPLING_ACLGRAPH
                ),
                "dspark_draft_top_k_cap": draft_top_k_cap,
            },
            # "dynamic_spec_config":{
            #     "method":"dspark",
            #     "physical_k":{}
            # }
            # "av_score_tolerance":0.01,
        },
    )

    if schedule == "adaptive":
        engine_kwargs["scheduler_cls"] = (
            "vllm.v1.core.sched.load_aware.LoadAwareScheduler"
        )
        engine_kwargs["prefill_schedule_interval"] = 1

    compact_draft_cache = DEEPINFER_COMPACT_DRAFT_CACHE and draft_top_k_cap is not None
    if compact_draft_cache:
        engine_kwargs["additional_config"]["ascend_compilation_config"]["dspark_compact_draft_cache"] = True

    print(
        "Benchmark config "
        f"mode={'deepinfer' if use_deepinfer else 'native'} "
        f"local_graph_costs={use_deepinfer and DEEPINFER_LOCAL_GRAPH_COSTS} "
        f"graph_delta_costs={use_deepinfer and DEEPINFER_GRAPH_DELTA_COSTS} "
        f"mixed_online_costs={mixed_online} mixed_marginal_costs={mixed_marginal} "
        f"confidence_temperature={speculative_config.get('deepinfer_confidence_temperature')} "
        f"temperature={sampling_params.temperature} "
        f"top_p={sampling_params.top_p} top_k={sampling_params.top_k} "
        f"gpu_memory_utilization={engine_kwargs['gpu_memory_utilization']} "
        f"max_num_seqs={max_num_seqs} "
        f"draft_sample_method={speculative_config['draft_sample_method']} "
        f"draft_threshold_top_k_cap={draft_top_k_cap} "
        f"compact_draft_cache={compact_draft_cache} "
        f"schedule={schedule} "
        f"adaptive_split_periods={(7, 10) if schedule == 'adaptive' else None} "
        f"separate_prefill_decode={speculative_config['deepinfer_separate_prefill_decode']} "
        f"prefill_intervals={speculative_config.get('deepinfer_prefill_intervals')} "
        f"sampling_aclgraph={sampling_aclgraph} "
        f"input_sha256={hashlib.sha256(json.dumps(inputs).encode()).hexdigest()}",
        flush=True,
    )
    llm = LLM(**engine_kwargs)

    os.makedirs(os.path.dirname(answers_file), exist_ok=True)

    t0 = time.perf_counter()
    if run_block_by_block:
        outputs = []
        for block_id, block_items in iter_fixed_batches(items, block_size):
            block_inputs = [x["prompt"] for x in block_items]
            block_name = block_items[0].get("mix_block_name", "unknown")
            print(f"Running block {block_id}: {block_name}, n={len(block_inputs)}")
            outputs.extend(llm.generate(block_inputs, sampling_params))
    else:
        outputs = llm.generate(inputs, sampling_params)
    dt = time.perf_counter() - t0

    total_prompt_tokens = 0
    total_completion_tokens = 0
    by_source = {}

    with open(answers_file, "w", encoding="utf-8") as f:
        for i, out in enumerate(outputs):
            item = items[i]
            text = out.outputs[0].text if out.outputs else ""
            prompt_tokens = len(getattr(out, "prompt_token_ids", []) or [])
            completion_tokens = len(out.outputs[0].token_ids) if out.outputs else 0

            total_prompt_tokens += prompt_tokens
            total_completion_tokens += completion_tokens

            source = item["source"]
            if source not in by_source:
                by_source[source] = {
                    "requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                }
            by_source[source]["requests"] += 1
            by_source[source]["prompt_tokens"] += prompt_tokens
            by_source[source]["completion_tokens"] += completion_tokens

            f.write(
                json.dumps(
                    {
                        "idx": i,
                        "source": source,
                        "source_idx": item["source_idx"],
                        "mix_block_name": item.get("mix_block_name"),
                        "mix_cycle_idx": item.get("mix_cycle_idx"),
                        "mix_block_pos": item.get("mix_block_pos"),
                        "mix_global_block_idx": item.get("mix_global_block_idx"),
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                        "text": text,
                        "model": model_name,
                        "draft_model": None if disable_spec_decode else draft_name,
                        "meta_info": json_safe(getattr(out, "metrics", None)),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    print(f"Done: n={len(outputs)}")
    print(f"Wall time: {dt:.2f}s")
    print(f"Requests/s: {len(outputs) / max(dt, 1e-6):.2f}")
    print(f"Prompt tokens: {total_prompt_tokens}")
    print(f"Completion tokens: {total_completion_tokens}")
    print(f"Prompt throughput: {total_prompt_tokens / max(dt, 1e-6):.2f} tok/s")
    print(f"Generation throughput: {total_completion_tokens / max(dt, 1e-6):.2f} tok/s")
    print(f"Total token throughput: {(total_prompt_tokens + total_completion_tokens) / max(dt, 1e-6):.2f} tok/s")
    print("By source:")
    for source, stats in by_source.items():
        print(
            f"  {source}: "
            f"requests={stats['requests']}, "
            f"prompt_tokens={stats['prompt_tokens']}, "
            f"completion_tokens={stats['completion_tokens']}"
        )
    print(f"Wrote: {answers_file}")

    if not disable_spec_decode:
        print_spec_metrics(llm, num_speculative_tokens=num_speculative_tokens)


if __name__ == "__main__":
    import argparse
    import multiprocessing as mp

    mp.freeze_support()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("native", "deepinfer"))
    parser.add_argument("--schedule", choices=("auto", "mixed", "separate", "adaptive"))
    parser.add_argument("--sampling-aclgraph", action=argparse.BooleanOptionalAction)
    args = parser.parse_args()
    use_deepinfer = ENABLE_DEEPINFER if args.mode is None else args.mode == "deepinfer"
    main(
        enable_deepinfer=use_deepinfer,
        schedule=args.schedule,
        sampling_aclgraph=args.sampling_aclgraph,
    )
