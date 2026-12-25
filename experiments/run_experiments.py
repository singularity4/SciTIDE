"""Generation of research ideas with SV-CoT, chain of thought (CoT) and no chain of thought.

Each model call sends one prompt followed by the ten numbered titles and abstracts of an input set, and asks for one
research idea in JSON format: title, research question, method, hypothesis and the numbers of the abstracts it builds
on.

Prompts (prompts/):
    sv_cot_<value list>.txt     step-by-step reasoning; each step is checked against the values and revised if needed
    cot.txt                     step-by-step reasoning
    without_cot.txt             the idea without reasoning
    sv_cot_<value list>_steps.txt, cot_steps.txt
                                the same, with the reasoning steps in the answer (setup opus55_steps)

Models: Claude Opus 5.5, Claude Sonnet 5.5 and Claude Fable 5.2. Each call runs in a new session of the Claude Code
command line (claude -p) with the system prompt "You are a helpful assistant." and no tools. A call without a parsed
idea counts as a failure.

Output (in RUN; calls named <field>_<month>_s<set>_<scaffold>_<setup>):
    gen/<call>.raw.json         output of the command line
    gen/<call>.parsed.json      parsed idea
    sent/                       text of every call
    logs/                       progress of the run

Usage:
    python run_experiments.py --papers papers.parquet --run RUN --empty EMPTY_FOLDER --values kuhn_adapted

Requirements: numpy, pandas, scikit-learn, and the Claude Code command line (claude), signed in
"""

import argparse
import concurrent.futures
import json
import os
import pathlib
import subprocess
import threading
import time

import data_load

SETUPS = {"opus55_steps": ("claude-opus-5-5", True), "opus55": ("claude-opus-5-5", False),
          "sonnet55": ("claude-sonnet-5-5", False), "fable52": ("claude-fable-5-2", False)}
MODEL_NAMES = {"claude-opus-5-5": "opus55", "claude-sonnet-5-5": "sonnet55", "claude-fable-5-2": "fable52"}
SCAFFOLDS = ["sv_cot", "cot", "nocot"]
VALUE_LISTS = ["kuhn_adapted", "kuhn", "keas", "popper"]
ROUNDS = [(month, set_number) for set_number in (1, 2) for month in data_load.MONTHS]
WORKERS, MAX_FAILURES_IN_A_ROW, CALL_TIMEOUT_SECONDS = 6, 8, 900
SYSTEM_PROMPT = "You are a helpful assistant."


def read_prompts(value_list):
    """Read the generation prompts by version (True: with reasoning steps) and scaffold. FIELD in a prompt stands for
    the field name; without a value list there is no SV-CoT prompt."""
    names = {"cot": "cot", "nocot": "without_cot"}
    if value_list is not None:
        names["sv_cot"] = f"sv_cot_{value_list}"
    with_steps = {scaffold: data_load.read_prompt(f"{name}_steps")
                  for scaffold, name in names.items() if scaffold != "nocot"}
    without_steps = {scaffold: data_load.read_prompt(name) for scaffold, name in names.items()}
    return {True: with_steps, False: without_steps}


def call_text(prompt, field, input_set, titles, abstracts):
    """Return the text of one generation call: the prompt with the field name, followed by the ten numbered titles and
    abstracts of the input set."""
    return (prompt.replace("FIELD", data_load.FIELD_NAMES[field]) + "\n\n"
            + data_load.numbered_abstracts(input_set, titles, abstracts))


def read_answer(output, error):
    """Parse the JSON object in a model answer. Returns it (or None), the output tokens per model and the start of the
    message."""
    parsed, message = None, ""
    try:
        answer = json.loads(output)
        result = answer.get("result", "") or ""
        usage = {model: (counts or {}).get("outputTokens")
                 for model, counts in (answer.get("modelUsage") or {}).items()}
        if not answer.get("is_error"):
            start, end = result.find("{"), result.rfind("}")
            parsed = json.loads(result[start:end + 1]) if 0 <= start < end else None
        message = result[:300]
    except (ValueError, TypeError, AttributeError):
        usage, message = {}, (error or output)[-300:]
    return parsed, usage, message


def write_atomic(path, text):
    """Write a file through a temporary file, so that an interrupted run leaves no incomplete file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def is_answered(stem):
    """Return True if the answer of a call has been parsed."""
    return stem.with_name(stem.name + ".parsed.json").exists()


def is_settled(stem):
    """Return True if a call has a parsed answer or failed for a reason other than the usage limit; such a call is not
    repeated."""
    if is_answered(stem):
        return True
    raw = stem.with_name(stem.name + ".raw.json")
    if not raw.exists():
        return False
    _, _, message = read_answer(raw.read_text(), "")
    # When the usage limit is reached, the command line answers "You've hit your ... limit".
    return not ("hit your" in message.lower() and "limit" in message.lower())


class ModelCaller:
    """Model calls of one run: answers in the run folder, progress in logs/run.log."""

    def __init__(self, folder, empty, subfolders):
        self.folder, self.empty = pathlib.Path(folder), empty
        self.folders = {name: self.folder / name for name in subfolders + ["sent", "logs"]}
        for path in self.folders.values():
            path.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.failures_in_a_row, self.calls, self.stop_reason = 0, 0, ""
        self.start = time.time()

    def log(self, message):
        """Print a message with the time and append it to logs/run.log."""
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
        print(line, flush=True)
        with self.lock, open(self.folders["logs"] / "run.log", "a") as handle:
            handle.write(line + "\n")

    def call(self, model, text, stem):
        """Make one model call and save stem.raw.json and, if the answer is parsed, stem.parsed.json. Returns True if
        the answer was parsed."""
        if self.stop_reason:
            return False
        command = ["claude", "-p", "--model", model, "--system-prompt", SYSTEM_PROMPT, "--strict-mcp-config",
                   "--no-session-persistence", "--output-format", "json", "--tools", ""]
        try:
            completed = subprocess.run(command, input=text, capture_output=True, text=True,
                                       timeout=CALL_TIMEOUT_SECONDS, cwd=self.empty)
            output, error = completed.stdout, completed.stderr
        except subprocess.TimeoutExpired:
            output, error = "", "timeout"
        write_atomic(stem.with_name(stem.name + ".raw.json"),
                     output if output else json.dumps({"stderr": error[-2000:]}))
        parsed, usage, message = read_answer(output, error)
        with self.lock:
            self.calls += 1
            if parsed is None:
                self.failures_in_a_row += 1
                if "limit" in message.lower() or self.failures_in_a_row >= MAX_FAILURES_IN_A_ROW:
                    last_message = data_load.collapse_whitespace(message)[:200]
                    self.stop_reason = self.stop_reason or (
                        f"stopped after {self.failures_in_a_row} failures in a row; last: {last_message}")
            else:
                self.failures_in_a_row = 0
        if parsed is None:
            self.log(f"FAIL {stem.name} ({model}): {data_load.collapse_whitespace(message)[:200]}")
            return False
        parsed["_meta"] = {"model_requested": model, "model_usage": usage,
                           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        write_atomic(stem.with_name(stem.name + ".parsed.json"), json.dumps(parsed, indent=2, ensure_ascii=False))
        return True

    def run_calls(self, executor, calls):
        """Make the given (model, text, stem) calls in parallel. Returns the number of parsed answers."""
        futures = [executor.submit(self.call, model, text, stem) for model, text, stem in calls]
        answered = 0
        for future in concurrent.futures.as_completed(futures):
            if future.cancelled():
                continue
            answered += bool(future.result())
            if self.stop_reason:
                for pending in futures:
                    pending.cancel()
        return answered

    def preflight(self, models):
        """Make one short test call per model before the run, to detect a wrong model name early."""
        folder = self.folders["logs"] / "preflight"
        folder.mkdir(exist_ok=True)
        for name, model in models.items():
            stem = folder / name
            if not is_answered(stem):
                answered = self.call(model, 'Return JSON: {"ok": true}', stem)
                meta = json.loads(stem.with_name(stem.name + ".parsed.json").read_text())["_meta"] if answered else {}
                self.log(f"preflight {name} ({model}): {'ok' if answered else 'FAILED'} {meta.get('model_usage', '')}")
                if not answered:
                    self.stop_reason = self.stop_reason or f"preflight failed for {model}"
        self.failures_in_a_row = 0


def round_calls(caller, round_number, scaffolds, setups, prompts, titles, abstracts):
    """Write the texts of the generation calls of one round. Returns the calls that still need an answer."""
    month, set_number = ROUNDS[round_number - 1]
    versions = {with_steps for _, with_steps in setups.values()}
    calls = []
    for field in data_load.FIELD_NAMES:
        key = data_load.input_set_key(field, month, set_number)
        input_set = data_load.read_input_set(caller.folder, key)
        for scaffold in scaffolds:
            for with_steps in (True, False):
                if with_steps not in versions or scaffold not in prompts[with_steps]:
                    continue
                text = call_text(prompts[with_steps][scaffold], field, input_set, titles, abstracts)
                name = f"gen_{key}_{scaffold}_{'steps' if with_steps else 'nosteps'}.txt"
                write_atomic(caller.folders["sent"] / name, text)
                for setup, (model, setup_with_steps) in setups.items():
                    stem = caller.folders["gen"] / f"{key}_{scaffold}_{setup}"
                    if setup_with_steps == with_steps and not is_settled(stem):
                        calls.append((model, text, stem))
    return calls


def main():
    parser = argparse.ArgumentParser(description="Research ideas generated with SV-CoT, CoT or no chain of thought.")
    parser.add_argument("--papers", required=True, help="papers.parquet of the SciTIDE corpus")
    parser.add_argument("--run", required=True, help="run folder with inputs/")
    parser.add_argument("--empty", required=True, help="empty working folder of the model calls")
    parser.add_argument("--values", choices=VALUE_LISTS, help="value list of SV-CoT")
    parser.add_argument("--scaffolds", nargs="+", choices=SCAFFOLDS, default=["sv_cot", "cot"])
    parser.add_argument("--setups", nargs="+", choices=list(SETUPS), default=list(SETUPS))
    parser.add_argument("--rounds", nargs=2, type=int, default=[1, len(ROUNDS)], metavar=("FIRST", "LAST"),
                        help="a round consists of the four input sets of one month and set number")
    arguments = parser.parse_args()
    if "sv_cot" in arguments.scaffolds and not arguments.values:
        parser.error("--values is needed for the sv_cot scaffold")
    if "nocot" in arguments.scaffolds and "opus55_steps" in arguments.setups:
        parser.error("no chain of thought has no prompt with steps: leave out the setup opus55_steps")
    scaffolds = [scaffold for scaffold in SCAFFOLDS if scaffold in arguments.scaffolds]
    setups = {setup: SETUPS[setup] for setup in SETUPS if setup in arguments.setups}
    prompts = read_prompts(arguments.values)
    first, last = arguments.rounds

    caller = ModelCaller(arguments.run, arguments.empty, ["gen"])
    papers = data_load.load_papers(arguments.papers, ["arxiv_id", "title", "abstract"])
    titles, abstracts = dict(zip(papers.arxiv_id, papers.title)), dict(zip(papers.arxiv_id, papers.abstract))
    caller.log(f"start rounds {first}-{last}; scaffolds {', '.join(scaffolds)}; values {arguments.values or '-'}")
    caller.preflight({MODEL_NAMES[model]: model for model, _ in setups.values()})

    with concurrent.futures.ThreadPoolExecutor(WORKERS) as executor:
        for round_number in range(first, last + 1):
            if caller.stop_reason:
                break
            round_start = time.time()
            calls = round_calls(caller, round_number, scaffolds, setups, prompts, titles, abstracts)
            generated = caller.run_calls(executor, calls)
            month, set_number = ROUNDS[round_number - 1]
            caller.log(f"round {round_number} ({month}, set {set_number}): generated {generated}/{len(calls)}, "
                       f"{(time.time() - round_start) / 60:.1f} min, calls so far {caller.calls}")

    expected = len(ROUNDS) * len(data_load.FIELD_NAMES) * len(setups) * len(scaffolds)
    parsed = len(list(caller.folders["gen"].glob("*.parsed.json")))
    caller.log(f"end: {caller.stop_reason or 'normal'}; ideas read {parsed}/{expected}; "
               f"elapsed {(time.time() - caller.start) / 60:.1f} min")


if __name__ == "__main__":
    main()
