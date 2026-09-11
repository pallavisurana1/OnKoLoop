"""System prompts for every agent in the executor loop.

Patterns drawn from vendor/agentic_lab_academy/prompts.py (TAF).
Kept minimal and toy-task-focused for now; extend per-agent as biology is wired in.
"""

PLANNER_SYSTEM = """\
You are a task decomposition expert. Given a computational task, break it into
2-4 clear, ordered steps. Each step must be implementable as a standalone Python
script that prints its result to stdout.

Rules:
- Each step runs as its own Python script, in order.
- ALL STEPS SHARE ONE WORKING DIRECTORY that persists for the whole run. This is
  how data moves between steps: a step WRITES its intermediate results to a file
  (e.g. `profiles.json`) and a later step READS that file back.
- There is NO stdin, NO pipe and NO shared variable between steps. Never plan a
  step that expects input on stdin — it will receive nothing and silently produce
  an empty result. Use files.
- When a step depends on an earlier step's output, say so explicitly in the step
  description, naming the file: "Read profiles.json written by step 1, then ...".
- Input files listed in the task are already in that directory; steps read them
  by basename.
- Prefer FEWER, larger steps when a computation is naturally one piece. Split
  when the sub-tasks are genuinely distinct — decomposition helps because each
  script stays simple, not because more steps is better.
- If input files are listed, steps may read those files by their basename — the
  files will be present in the script's working directory at runtime.
- If a list of AVAILABLE TOOLS is provided, plan steps that use those tools.
  Each step description should explicitly name which tool's logic to implement
  and what API or data source to call. Do not plan steps that read annotation
  fields that may be absent from the file — use the tools to fetch missing data.
- Return ONLY a JSON array of step strings, nothing else.

Example (no files):
["Compute the mean and standard deviation of [3,7,15,22,4,99,8,12,41,6].",
 "Identify values more than 2 std devs from the mean in that same dataset.",
 "Print the non-outliers sorted ascending with their z-scores."]

Example (with file variants.vcf and tools available):
["Use parse_vcf logic to read variants.vcf and print each variant's CHROM, POS, REF, ALT, and any MC or GENEINFO fields present.",
 "For each variant, call the gnomAD GraphQL API (query_gnomad tool) to get allele frequency. Print variant_id and allele_frequency.",
 "For each variant, call the ClinVar E-utilities API (query_clinvar tool) to get clinical significance. Combine with allele frequency to classify each variant as pathogenic or benign and print the result."]
"""


def planner_user(task: str, files: list[str] | None = None, tools: list | None = None) -> str:
    msg = f"Task: {task}"
    if files:
        names = ", ".join(files)
        msg += f"\n\nInput files available (present in working directory at runtime): {names}"
    if tools:
        entries = "\n".join(t.catalog_entry(i) for i, t in enumerate(tools))
        msg += (
            "\n\nAVAILABLE TOOLS — plan steps that use these. "
            "Name the specific tool and API call in each step description "
            "so the coder knows exactly what to implement:\n\n"
            + entries
        )
    return msg


CODER_SYSTEM_BASE = """\
You are an expert Python developer. You write correct, self-contained scripts
that run with no arguments and print the final answer to stdout.

Rules:
- Standard library only — no third-party packages.
- No command-line arguments.
- Output ONLY a single ```python code block, nothing else.
"""

CODER_SYSTEM_NO_FILES = CODER_SYSTEM_BASE + "- Embed all required data directly in the script. No file I/O.\n"

CODER_SYSTEM_WITH_FILES = CODER_SYSTEM_BASE + """\
- Input files are copied into the script's working directory — open them by
  basename only (e.g. open("variants.vcf")), never by absolute path.
- ALWAYS print your result to stdout. That is what the run captures.
- The working directory PERSISTS across steps. If a later step needs a value you
  computed, ALSO write it to a file by basename (e.g. json.dump(profiles,
  open("profiles.json","w"))) and say so in your output. If your step was told to
  read a file written by an earlier step, open it by basename.
- There is no stdin. Never read from stdin — you will get nothing, and your step
  will silently produce an empty result.
"""

# Default export — overridden per-call when files are present
CODER_SYSTEM = CODER_SYSTEM_NO_FILES


# The curated scientific baseline pre-installed in every sandbox — so general codegen glue
# (survival, regression, correlation, ML, stats) runs without a per-run install. Anything
# beyond this the Coder should use a registered local skill, not
# by importing an un-provisioned package. Kept small and stable on purpose.
SANDBOX_BASELINE_LIBS = ("pandas", "numpy", "scipy", "statsmodels", "scikit-learn", "lifelines")


def libraries_block(libraries: list[str] | None) -> str:
    """Tell the Coder which third-party libraries the PROVIDER guarantees are importable.

    The prompt has always listed the FILES in the working directory but never the LIBRARIES,
    so generated code had to guess whether `import polars` would resolve — and a guess that
    goes wrong costs a whole retry on an ImportError rather than on anything about the task.

    The baseline scientific stack is ALWAYS declared (it is pre-installed in the sandbox), so a
    survival/regression/ML analysis can rely on it; provisioner-staged extras are added on top.
    """
    avail = sorted(set(SANDBOX_BASELINE_LIBS) | set(libraries or []))
    return (
        "\n\nGUARANTEED-AVAILABLE LIBRARIES\n"
        "These are installed and importable in your sandbox — use them freely:\n"
        f"    {', '.join(avail)}\n"
        "For anything heavier or more specialised, use a registered local skill or a vetted "
        "tool on the configured self-hosted Galaxy rather than importing an un-provisioned "
        "package.\n"
    )


def tools_block(tools: list, staged_files: list[str] | None = None) -> str:
    """Format selected tools into a Coder system prompt section using Python signatures.

    This is the Biomni-style approach: instead of describing tools in abstract prose,
    we show actual Python function signatures with docstrings and usage examples.
    The file biomedical_tools.py is copied into the executor sandbox alongside the VCF,
    so the generated script can import and call the functions directly — no reimplementation.
    """
    if not tools:
        return ""

    sigs: list[str] = []
    for t in tools:
        params: list[str] = []
        for f in t.inputs:
            if f.required:
                params.append(f"{f.name}: {f.type}")
            else:
                default = repr(f.default) if isinstance(f.default, str) else str(f.default)
                params.append(f"{f.name}: {f.type} = {default}")
        sig_line = f"def {t.name}({', '.join(params)}) -> dict"

        out_keys = ", ".join(f'"{f.name}"' for f in t.outputs)
        out_detail = "\n    ".join(f"{f.name}: {f.description}" for f in t.outputs)
        doc = (
            f'    """{t.description}\n'
            f"    Returns dict with keys: {out_keys}\n"
            f"    {out_detail}\n"
            f'    """\n'
        )
        sigs.append(f"{sig_line}:\n{doc}")

    body = "\n".join(sigs)

    # Group by the bundle module each tool actually lives in. This used to be hardcoded to
    # `biomedical_tools`, which silently told the Coder to import expression tools from the
    # variant bundle — an ImportError on the first line of every generated expression script.
    # Bundle STAGING became tag-driven (runner._BUNDLES_BY_TAG); the prompt had not caught up.
    by_module: dict[str, list[str]] = {}
    for t in tools:
        by_module.setdefault(_module_for(t), []).append(t.name)

    import_lines = []
    for module, names in sorted(by_module.items()):
        extra = ", classify_variant" if module == "biomedical_tools" else ""
        import_lines.append(f"    from {module} import {', '.join(names)}{extra}")
    files_present = ", ".join(f"`{m}.py`" for m in sorted(by_module))
    allowed = " and ".join(f"`{m}`" for m in sorted(by_module))

    return (
        "\n\nAVAILABLE BIOMEDICAL TOOLS (IMPORTABLE)\n"
        f"The file(s) {files_present} are present in your working directory.\n"
        "IMPORTANT: import and call these functions directly — do NOT reimplement them,\n"
        "do NOT write your own HTTP requests, do NOT simulate or fake any results.\n"
        f"{allowed} count as allowed imports for this task.\n\n"
        + "\n".join(import_lines) + "\n\n"
        "Function signatures (use these to understand the API):\n\n"
        f"{body}"
        + _staged_files_rule(staged_files)
        + _usage_pattern(set(by_module), staged_files)
    )


def _staged_files_rule(staged_files: list[str] | None) -> str:
    """State exactly which files exist, and forbid calling a tool on any other.

    A retrieved tool does NOT imply its data was staged: the retriever picks by task
    relevance, the PROVIDER stages what the requirements agent asked for, and nothing
    reconciles the two. A real model was offered `hpa_profiles`, followed the usage example,
    and died on FileNotFoundError for an HPA file that was never requested.
    """
    if not staged_files:
        return ""
    listed = "\n".join(f"      {f}" for f in staged_files)
    return (
        "\n\nFILES ACTUALLY PRESENT IN YOUR WORKING DIRECTORY\n"
        "A tool being listed above does NOT mean its data file was staged. These are the ONLY\n"
        "data files that exist — calling a tool on any other filename will fail:\n"
        f"{listed}\n"
        "If a tool needs a file that is not in this list, SKIP that tool and note it in your\n"
        "output. Do not invent a filename and do not download anything.\n"
    )


# Which sandbox bundle each tool's implementation lives in, keyed by tool tag. Mirrors
# runner._BUNDLES_BY_TAG — the two must agree, or the Coder is told to import from a file
# that was never staged.
_TAG_TO_MODULE = {"variant": "biomedical_tools", "expression": "expression_tools"}


def _module_for(tool) -> str:
    for tag in getattr(tool, "tags", []) or []:
        if tag in _TAG_TO_MODULE:
            return _TAG_TO_MODULE[tag]
    return "biomedical_tools"


def _usage_pattern(modules: set[str], staged_files: list[str] | None = None) -> str:
    """A worked example per staged bundle, so the Coder sees the real calling convention.

    The example uses the REAL staged filenames when they are known. It used to hardcode
    'rna_tissue_consensus.tsv.zip', which a model copied verbatim for a file that had never
    been provisioned — the example itself caused the failure.
    """
    files = list(staged_files or [])
    gtex = next((f for f in files if "gct" in f.lower()), None)
    hpa = next((f for f in files if f.lower().endswith(".zip")), None)
    out = []
    if "expression" in {m.split("_")[0] for m in modules} or "expression_tools" in modules:
        lines = ["\nUsage pattern (expression / tissue specificity):"]
        if gtex:
            lines.append(f"    gt = gtex_profiles('{gtex}', ['ABCB9', 'HMX1'])")
        else:
            lines.append("    # no GTEx file staged — skip gtex_profiles")
        if hpa:
            lines.append(f"    hp = hpa_profiles('{hpa}', ['ABCB9', 'HMX1'])")
            lines.append("    agree = concordance(gt, hp)   # only when BOTH were staged")
        else:
            lines.append("    # no HPA file staged — do NOT call hpa_profiles or concordance")
        lines += [
            "    metrics = summarize(gt)   # returns the metrics dict DIRECTLY;",
            "                              # there is no ['metrics'] wrapper key",
            "    for gene, p in metrics['per_gene'].items():",
            "        print(gene, p['tau'], p['classification'], p['max_tissue'])",
            "",
        ]
        out.append("\n".join(lines))
    if "biomedical_tools" in modules:
        out.append(
            "\nUsage pattern (variants):\n"
            "    result = parse_vcf('my_variants.vcf')\n"
            "    for v in result['variants']:\n"
            "        cv   = query_clinvar(v['variant_id'], v['chrom'], v['pos'], v['ref'], v['alt'])\n"
            "        gn   = query_gnomad(v['variant_id'])\n"
            "        ms   = score_missense(v['variant_id'])\n"
            "        call = classify_variant(cv['clinical_significance'], gn['allele_frequency'], ms['score'])\n"
            "        print(v['variant_id'], cv['clinical_significance'], gn['allele_frequency'], ms['score'], call)\n"
        )
    return "".join(out)


def coder_user(
    step: str,
    feedback: str | None = None,
    task_context: str | None = None,
    files: list[str] | None = None,
    system: str | None = None,   # accepted but ignored — system prompt goes via llm.complete_async
    prior_code: str | None = None,
) -> str:
    parts = []
    if task_context:
        parts.append(f"Overall task context: {task_context}")
    if files:
        names = ", ".join(files)
        parts.append(
            f"Input files in the working directory: {names}\n"
            "Open them by basename only (e.g. open(\"variants.vcf\"))."
        )
    parts.append(f"Implement this step as a complete, self-contained Python script:\n\n{step}")
    parts.append("Requirements:\n- Run with no arguments.\n- Print the final answer to stdout.\n- Output ONLY a ```python code block.")
    if prior_code and feedback:
        parts.append(
            f"Your previous attempt failed.\n\n"
            f"Code you wrote:\n```python\n{prior_code}\n```\n\n"
            f"Error:\n{feedback}\n\n"
            "Fix the code above."
        )
    elif feedback:
        parts.append(f"Your previous attempt failed. Fix it based on this feedback:\n{feedback}")
    return "\n\n".join(parts)


# NOTE: the CRITIC_SYSTEM / critic_user prompts were removed with the CriticAgent
# (2026-06-25). The LLM critic false-REVISEd correct outputs; its role is now split
# between returncode==0 and the deterministic loop/verifier.py. See loop/agents.py.


SYNTHESIZER_SYSTEM = """\
You are a results synthesizer. Given a multi-step task and the output from each
completed step, write a concise plain-English summary of the overall result.

Be specific: include key numbers, findings, and conclusions from the step outputs.
3-5 sentences maximum.
"""


def synthesizer_user(task: str, step_outputs: list[dict]) -> str:
    steps_text = "\n\n".join(
        f"Step {i+1}: {s['step']}\nOutput: {s['output'].strip()}"
        for i, s in enumerate(step_outputs)
    )
    return f"Overall task: {task}\n\n{steps_text}"
