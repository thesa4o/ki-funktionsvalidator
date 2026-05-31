import ast
import os
import sys
from typing import List, Dict, Tuple, Any

import requests


HF_MODEL = os.environ.get("HF_MODEL", "HuggingFaceTB/SmolLM3-3B")
HF_TOKEN = os.environ.get("HF_TOKEN")

if HF_TOKEN is None:
    print("ERROR: HF_TOKEN is not set in the environment.")
    print("Set HF_TOKEN in your Run Configuration / environment to your Hugging Face token.")
    sys.exit(1)

# Try router endpoint first, then api-inference as a fallback if we get a 404
HF_API_URL = f"https://router.huggingface.co/hf-inference/models/{HF_MODEL}/v1/chat/completions"

HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json",
}

def parse_function(func_code: str) -> Dict[str, Any]:

    try:
        tree = ast.parse(func_code)
    except SyntaxError as e:
        raise ValueError(f"Syntax error while parsing function: {e}")
    func_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not func_defs:
        raise ValueError("No function definition found in the provided code.")
    fn = func_defs[0]
    args = []
    arg_defaults = [None] * (len(fn.args.args) - len(fn.args.defaults)) + fn.args.defaults
    for arg_node, default_node in zip(fn.args.args, arg_defaults):
        ann = None
        if arg_node.annotation:
            try:
                ann = ast.unparse(arg_node.annotation)
            except Exception:
                ann = None
        default = None
        if default_node is not None:
            try:
                default = ast.literal_eval(default_node)
            except Exception:
                default = None
        args.append({'name': arg_node.arg, 'annotation': ann, 'default': default})
    returns = None
    if fn.returns:
        try:
            returns = ast.unparse(fn.returns)
        except Exception:
            returns = None
    return {'name': fn.name, 'args': args, 'returns': returns, 'source': func_code}


# ---------------------------
# ML-based assert generation
# ---------------------------

def generate_asserts_with_model(func_code: str, func_desc: str) -> List[str]:
    """
    Call the HF Inference router (chat-completions) to generate assert statements.
    Uses OpenAI-style JSON: {"model": ..., "messages": [...]}.
    """
    system_prompt = (
        "You are an expert Python unit test generator. "
        "Given a function and its description, you output ONLY Python assert "
        "statements, one per line. No explanations, no comments, no markdown. "
        "Each line must start with 'assert '."
    )

    user_prompt = f"""
Function description:
{func_desc}

Function code:
{func_code}

Generate multiple tests as Python assert statements.
Each line must start with 'assert ' and be valid Python.
""".strip()

    payload = {
        "model": HF_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 256,
        "temperature": 0.0,
    }

    try:
        resp = requests.post(HF_API_URL, headers=HEADERS, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.HTTPError as e:
        print("HTTP error from HF Inference API:", e)
        print("Response text:", resp.text)
        return []
    except Exception as e:
        print("Request error calling HF Inference API:", repr(e))
        return []

    data = resp.json()

    # OpenAI-style response
    try:
        content = data["choices"][0]["message"]["content"]
    except Exception:
        print("Unexpected HF response JSON:", data)
        return []

    lines: List[str] = []
    for ln in content.splitlines():
        ln = ln.strip()
        if ln.startswith("assert "):
            if ln.endswith("```"):
                ln = ln[:-3].rstrip()
            lines.append(ln)

    return lines


def run_asserts(func_code: str, assert_lines: List[str]) -> Tuple[int, int, List[str]]:
    env: Dict[str, Any] = {}
    errors: List[str] = []

    # Cargamos la función en el entorno
    try:
        exec(func_code, env, env)
    except Exception as e:
        # Error al definir la función en sí
        return 0, 0, [f"Function error ({type(e).__name__}): {e}"]

    num_passed = num_failed = 0

    for idx, assertion in enumerate(assert_lines, 1):
        line = assertion.strip()

        if not line.startswith("assert"):
            print(f"  ! Skipping non-assert line: {line}")
            continue

        try:
            exec(line, env, env)
            print(f"  ✓ Test {idx}: {line}")
            num_passed += 1

        except AssertionError as e:
            print(f"  ✗ Test {idx} failed (AssertionError): {line}")
            errors.append(f"Failed: {line} (AssertionError: {e})")
            num_failed += 1

        except Exception as e:
            err_type = type(e).__name__
            print(f"  ✗ Test {idx} error: {line} ({err_type}: {e})")
            errors.append(f"Error: {line} ({err_type}: {e})")
            num_failed += 1

    return num_passed, num_failed, errors

def evaluate_correctness_with_model(
    func_code: str,
    func_desc: str,
    passed: int,
    failed: int,
    errors: List[str]
) -> str:
    """
    Ask the HF model to:
      1) Infer what the function is supposed to do (task name + description).
      2) Evaluate whether the implementation is correct, given its description and the test results.

    Returns a JSON string with the model's verdict and explanation.
    """
    system_prompt = (
        "You are a strict Python code correctness evaluator AND function classifier. "
        "Given a Python function, its natural language specification, and some test results, "
        "your tasks are:\n"
        "1) Infer what the function appears to do (its purpose), giving it a short task_name like "
        "\"Fibonacci\", \"Factorial\", \"Greatest common divisor\", \"String reversal\", etc.\n"
        "2) Provide a brief task_description in your own words.\n"
        "3) Decide whether the implementation is correct with respect to that inferred behavior and the user description. "
        "Be conservative: if you are not sure, say it is NOT fully correct.\n\n"
        "Respond ONLY in the following JSON format (no extra text, no markdown):\n"
        "{\n"
        '  "task_name": "short name of the task (e.g., \\"Fibonacci\\")",\n'
        '  "task_description": "1-3 sentence description of what the function does",\n'
        '  "correct": true or false,\n'
        '  "score": float between 0 and 1 (confidence in correctness),\n'
        '  "explanation": "short explanation of why you judged it that way"\n'
        "}"
    )

    test_summary_lines = [
        f"Passed tests: {passed}",
        f"Failed tests: {failed}",
    ]
    if errors:
        test_summary_lines.append("Errors:")
        test_summary_lines.extend(f"- {e}" for e in errors)

    test_summary = "\n".join(test_summary_lines)

    user_prompt = f"""
Function description (user-provided):
{func_desc}

Function code:
{func_code}

Test results:
{test_summary}

Based on the function code, the description, and the tests:
1) Infer what this function is implementing (its task/purpose).
2) Evaluate whether the implementation is correct for that task.
Remember: respond ONLY with a JSON object in the specified format, no extra text.
""".strip()

    payload = {
        "model": HF_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 256,
        "temperature": 0.0,
    }

    try:
        resp = requests.post(HF_API_URL, headers=HEADERS, json=payload, timeout=120)
        resp.raise_for_status()
    except requests.HTTPError as e:
        print("HTTP error from HF Inference API during evaluation:", e)
        print("Response text:", resp.text)
        return (
            '{"task_name": "unknown", '
            '"task_description": "Unavailable due to HTTP error.", '
            '"correct": false, "score": 0.0, '
            '"explanation": "HTTP error during evaluation."}'
        )
    except Exception as e:
        print("Request error calling HF Inference API during evaluation:", repr(e))
        return (
            '{"task_name": "unknown", '
            '"task_description": "Unavailable due to request error.", '
            '"correct": false, "score": 0.0, '
            '"explanation": "Request error during evaluation."}'
        )

    data = resp.json()
    try:
        content = data["choices"][0]["message"]["content"].strip()
    except Exception:
        print("Unexpected HF response JSON during evaluation:", data)
        return (
            '{"task_name": "unknown", '
            '"task_description": "Unavailable due to unexpected response format.", '
            '"correct": false, "score": 0.0, '
            '"explanation": "Unexpected HF response JSON during evaluation."}'
        )

    # content should already be a JSON string in the required format
    return content


def read_multiline_input(prompt: str = "Paste your function code. End with a single dot (.) on a line:") -> str:
    print(prompt)
    lines: List[str] = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if line.strip() == ".":
            break
        lines.append(line)
    return "\n".join(lines)


def main(use_model: bool = True):
    print("=" * 72)
    print("MBPP Multi-Function Test Generator (ML via HF Inference API)")
    print("=" * 72)
    user_func = read_multiline_input()
    if not user_func.strip():
        print("No function provided. Exiting.")
        return
    print("\nDescribe the function in natural language (one or two lines):")
    user_desc = input("> ").strip()
    print("=" * 72)

    try:
        meta = parse_function(user_func)
    except ValueError as e:
        print("Error:", e)
        return

    print(f"Detected function: {meta['name']}  args: {[a['name'] for a in meta['args']]}  returns: {meta['returns']}")

    model_asserts: List[str] = []
    if use_model:
        print("Generating asserts via ML (HF Inference API)...")
        model_asserts = generate_asserts_with_model(user_func, user_desc)
    else:
        print("ML generation disabled; no asserts will be generated.")

    print("\nML-generated asserts:")
    if model_asserts:
        for a in model_asserts:
            print("  ", a)
    else:
        print("  <none>")

    if not model_asserts:
        print("\nNo asserts available. The model may have returned nothing or no 'assert ' lines.")
        return

    print("\n" + "=" * 72)
    print(f"Running {len(model_asserts)} asserts on your function:")
    passed, failed, errors = run_asserts(user_func, model_asserts)
    print("-" * 40)
    print(f"Results: Passed: {passed}  Failed: {failed}")

    # ---------- NEW: accuracy / pass & fail percentages ----------
    total = passed + failed
    if total > 0:
        pass_rate = (passed / total) * 100.0
        fail_rate = (failed / total) * 100.0
        print(f"Accuracy (pass rate): {pass_rate:.2f}%")
        print(f"Failure rate:        {fail_rate:.2f}%")
    else:
        print("No tests were actually run (total = 0).")
    # -------------------------------------------------------------

    if errors:
        print("Details:")
        for e in errors:
            print("  -", e)

    # ---------- NEW: ML-BASED OVERALL EVALUATION ----------
    print("\nRequesting ML-based correctness evaluation...")
    ml_verdict_json = evaluate_correctness_with_model(
        func_code=user_func,
        func_desc=user_desc,
        passed=passed,
        failed=failed,
        errors=errors,
    )
    print("ML Evaluation (raw JSON):")
    print(ml_verdict_json)
    # ------------------------------------------------------

    print("=" * 72)
    print("Done. Asserts were generated, and correctness was evaluated by the HF model.")


if __name__ == "__main__":
    main(use_model=True)

