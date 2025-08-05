"""Cloaking Engine for EdgeCodeCloak (ECC)
-------------------------------------------------
Pipeline:
1. *Anonymisation*  – libCST AST rewrite using placeholder identifiers (VAR*/FUNC*).
2. *Local Privacy‑LLM Check*  – ensures no sensitive tokens leak before cloud call.
3. *Cloud LLM*  – completion on anonymised code only.
4. *De‑anonymisation* – maps placeholders back to original identifiers.

This version adds:
- A helper `run_task` suitable for dataset batch processing.
- Robust built‑in name whitelist.
- Minor refactors for clarity.

"""

from __future__ import annotations

import os
import json
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, Tuple, List

import libcst as cst
from llama_cpp import Llama
from openai import OpenAI

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class AnonymizationResult:
    code: str
    var_map: Dict[str, str]
    func_map: Dict[str, str]


# ---------------------------------------------------------------------------
# CST Transformer – identifier masking
# ---------------------------------------------------------------------------

_ALLOWED_BUILTINS: List[str] = [
    # Language keywords & common built‑ins that must stay unchanged
    "print",
    "range",
    "len",
    "abs",
    "min",
    "max",
    "sum",
]


class _RenameTransformer(cst.CSTTransformer):
    """
    Rename all variables/functions to VAR*/FUNC* placeholders.
    Additionally, cloak all docstrings (function, class, module) and remove all comments for privacy protection.
    """

    def __init__(self):
        self.var_map: Dict[str, str] = OrderedDict()
        self.func_map: Dict[str, str] = OrderedDict()
        self.cnt_var: int = 0
        self.cnt_func: int = 0

    # ------------- Variable/Function Mapping Utilities -------------
    def _map_var(self, name: str) -> str:
        if name not in self.var_map:
            self.cnt_var += 1
            self.var_map[name] = f"VAR{self.cnt_var}"
        return self.var_map[name]

    def _map_func(self, name: str) -> str:
        if name not in self.func_map:
            self.cnt_func += 1
            self.func_map[name] = f"FUNC{self.cnt_func}"
        return self.func_map[name]

    # ------------- CST Hooks -------------
    def leave_FunctionDef(self, original_node, updated_node):
        """
        Rename function and cloak function-level docstring (if present).
        """
        new_name = self._map_func(original_node.name.value)
        # Check for and cloak the function's docstring (first statement, if SimpleString)
        if (
            len(updated_node.body.body) > 0
            and isinstance(updated_node.body.body[0], cst.SimpleStatementLine)
            and isinstance(updated_node.body.body[0].body[0], cst.Expr)
            and isinstance(updated_node.body.body[0].body[0].value, cst.SimpleString)
        ):
            # Replace docstring with a generic message
            cloaked_doc = updated_node.body.body[0].with_changes(
                body=[cst.Expr(cst.SimpleString('"CLOAKED DOCSTRING"'))]
            )
            new_body = [cloaked_doc] + list(updated_node.body.body[1:])
            return updated_node.with_changes(
                name=original_node.name.with_changes(value=new_name),
                body=updated_node.body.with_changes(body=new_body),
            )
        else:
            return updated_node.with_changes(name=original_node.name.with_changes(value=new_name))

    def leave_ClassDef(self, original_node, updated_node):
        """
        Cloak class-level docstring (if present).
        """
        if (
            len(updated_node.body.body) > 0
            and isinstance(updated_node.body.body[0], cst.SimpleStatementLine)
            and isinstance(updated_node.body.body[0].body[0], cst.Expr)
            and isinstance(updated_node.body.body[0].body[0].value, cst.SimpleString)
        ):
            cloaked_doc = updated_node.body.body[0].with_changes(
                body=[cst.Expr(cst.SimpleString('"CLOAKED DOCSTRING"'))]
            )
            new_body = [cloaked_doc] + list(updated_node.body.body[1:])
            return updated_node.with_changes(body=updated_node.body.with_changes(body=new_body))
        return updated_node

    def leave_Module(self, original_node, updated_node):
        """
        Cloak module-level docstring (if present).
        """
        body = list(updated_node.body)
        if (
            body
            and isinstance(body[0], cst.SimpleStatementLine)
            and isinstance(body[0].body[0], cst.Expr)
            and isinstance(body[0].body[0].value, cst.SimpleString)
        ):
            new_doc = body[0].with_changes(
                body=[cst.Expr(cst.SimpleString('"CLOAKED DOCSTRING"'))]
            )
            new_body = [new_doc] + body[1:]
            return updated_node.with_changes(body=new_body)
        return updated_node

    def leave_Param(self, original_node, updated_node):
        """
        Rename function parameters.
        """
        new_var = self._map_var(original_node.name.value)
        return updated_node.with_changes(name=updated_node.name.with_changes(value=new_var))

    def leave_Name(self, original_node, updated_node):
        """
        Rename all variable and function names unless in the allowed builtins whitelist.
        """
        ident = original_node.value
        if ident in _ALLOWED_BUILTINS:
            return updated_node  # Do not touch builtins
        if ident in self.func_map:
            return updated_node.with_changes(value=self.func_map[ident])
        return updated_node.with_changes(value=self._map_var(ident))

    def leave_EmptyLine(self, original_node, updated_node):
        """
        Remove comments from empty lines (trailing comments).
        """
        if updated_node.comment is not None:
            return updated_node.with_changes(comment=None)
        return updated_node

    def leave_SimpleStatementLine(self, original_node, updated_node):
        """
        Remove comments at the end of code lines.
        """
        if updated_node.trailing_whitespace.comment is not None:
            return updated_node.with_changes(
                trailing_whitespace=updated_node.trailing_whitespace.with_changes(comment=None)
            )
        return updated_node


# ---------------------------------------------------------------------------
# Anonymise / deanonymise helpers
# ---------------------------------------------------------------------------
def anonymize_code(src: str) -> AnonymizationResult:
    """Return anonymised code and mapping tables."""
    tree = cst.parse_module(src)
    tx = _RenameTransformer()
    anon_tree = tree.visit(tx)
    return AnonymizationResult(code=anon_tree.code, var_map=tx.var_map, func_map=tx.func_map)


def deanonymize_code(src: str, var_map: Dict[str, str], func_map: Dict[str, str]) -> str:
    """Reverse mapping of placeholders back to real identifiers."""
    # Function names first (to avoid clobbering VAR inside FUNC names)
    for real, placeholder in func_map.items():
        src = src.replace(placeholder, real)
    for real, placeholder in var_map.items():
        src = src.replace(placeholder, real)
    return src


# ---------------------------------------------------------------------------
# Local Privacy LLM (DeepSeek‑Coder‑V2‑Lite via llama‑cpp)
# ---------------------------------------------------------------------------
_model = None  # cached global instance

def _load_local_llm(model_path: str, *, n_gpu_layers: int = 4):
    global _model
    if _model is None:
        _model = Llama(
            model_path=model_path,
            n_gpu_layers=n_gpu_layers,
            n_ctx=4096,
            chat_format="deepseek",
            temperature=0.0,
            top_p=0.0,
            verbose=False,
        )
    return _model


def privacy_llm_check(anon_code: str, model_path: str):
    """Run a *no‑output* completion as a sanity‑check that code is anonymised."""
    llm = _load_local_llm(model_path)
    with open("prompts\prompt_local.txt", 'r', encoding='utf-8') as f:
        sys_prompt = f.read()
    prompt = f"role:system, content:{sys_prompt};\n\n```role:user, content:python\n{anon_code}\n```"

    anon_code = llm(prompt, max_tokens=512)['choices'][0]['text'].strip()

    return anon_code


# --------------------------------------------------------------------------
# Cloud LLM call (API)
# --------------------------------------------------------------------------
def cloud_llm(anon_code: str, api_key: str, *, model: str = "deepseek-chat", base_url: str = "https://api.deepseek.com") -> str:
    client = OpenAI(api_key=api_key, base_url=base_url)
    with open("prompts\humaneval_prompt_cloud.txt", 'r', encoding='utf-8') as f:
        sys_prompt = f.read()
    
    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"```python\n{anon_code}\n```"},
    ]
    resp = client.chat.completions.create(model=model, messages=messages, stream=False)
    return resp.choices[0].message.content.strip()


# --------------------------------------------------------------------------
# Public pipeline util
# --------------------------------------------------------------------------
def process_code(raw_code: str, api_key: str, local_model_path: str) -> Tuple[str, AnonymizationResult]:
    """End‑to‑end processing.
    Returns (final_code, anonymisation_meta)."""
    anon = anonymize_code(raw_code)
    anon.code = privacy_llm_check(anon.code, local_model_path)
    cloud_reply = cloud_llm(anon.code, api_key)
    final_code = deanonymize_code(cloud_reply, anon.var_map, anon.func_map)
    
    return final_code, anon.code


# ---------------------------------------------------------------------------
# Dataset helper for batch processing
# ---------------------------------------------------------------------------
def run_task(task_prompt: str, *, api_key: str, local_model_path: str) -> str:
    """Convenience wrapper used by the runner script – returns generated code only."""
    final_code, anon_code = process_code(task_prompt, api_key, local_model_path)
    
    return final_code, anon_code


if __name__ == "__main__":
    import argparse, sys

    parser = argparse.ArgumentParser(description="EdgeCodeCloak single‑file processor")
    parser.add_argument("filepath", help="Path to Python file to cloak & complete")
    parser.add_argument("--api_key", required=True, help="DeepSeek API key")
    parser.add_argument(
        "--model_path",
        default=os.getenv("ECC_LOCAL_MODEL", "DeepSeek-Coder-V2-Lite-Instruct-Q4_K_M.gguf"),
        help="Local gguf model path",
    )
    args = parser.parse_args()

    with open(args.filepath, "r", encoding="utf-8") as fh:
        source = fh.read()

    completed_code, _ = process_code(source, args.api_key, args.model_path)
    print(completed_code)
